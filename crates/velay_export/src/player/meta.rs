//! The Meta Platform SDK on Quest: the entitlement check the Horizon
//! Store requires, product prices and in-app purchases, behind [`StoreHost`].
//!
//! The SDK's C API lives in `libovrplatformloader.so`, which the Quest build ships from Meta's
//! Platform SDK download; it is loaded at runtime with `dlopen`, so building Velay needs no SDK
//! and a game without `export.meta_app_id` never loads it. Requests are matched to replies by
//! their request id, so no message-type constants are hard-coded.

use super::store::{StoreHost, StoreResult};
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use velay_core::{StoreProduct, StoreRequest};

type Request = u64;
type Handle = *mut c_void;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

/// The SDK functions Velay uses.
struct Api {
    init_android: unsafe extern "C" fn(*const c_char, *mut c_void, *mut c_void) -> c_int,
    is_viewer_entitled: unsafe extern "C" fn() -> Request,
    products_by_sku: unsafe extern "C" fn(*const *const c_char, c_int) -> Request,
    viewer_purchases: unsafe extern "C" fn() -> Request,
    checkout: unsafe extern "C" fn(*const c_char) -> Request,
    pop_message: unsafe extern "C" fn() -> Handle,
    free_message: unsafe extern "C" fn(Handle),
    request_id: unsafe extern "C" fn(Handle) -> Request,
    is_error: unsafe extern "C" fn(Handle) -> bool,
    get_error: unsafe extern "C" fn(Handle) -> Handle,
    error_message: unsafe extern "C" fn(Handle) -> *const c_char,
    product_array: unsafe extern "C" fn(Handle) -> Handle,
    product_array_size: unsafe extern "C" fn(Handle) -> usize,
    product_array_get: unsafe extern "C" fn(Handle, usize) -> Handle,
    product_sku: unsafe extern "C" fn(Handle) -> *const c_char,
    product_name: unsafe extern "C" fn(Handle) -> *const c_char,
    product_price: unsafe extern "C" fn(Handle) -> *const c_char,
    purchase_array: unsafe extern "C" fn(Handle) -> Handle,
    purchase_array_size: unsafe extern "C" fn(Handle) -> usize,
    purchase_array_get: unsafe extern "C" fn(Handle, usize) -> Handle,
    purchase_sku: unsafe extern "C" fn(Handle) -> *const c_char,
    /// Receipts and consumables (optional: older loaders lack them, and buying still works).
    get_purchase: Option<unsafe extern "C" fn(Handle) -> Handle>,
    purchase_str_id: Option<unsafe extern "C" fn(Handle) -> *const c_char>,
    consume: Option<unsafe extern "C" fn(*const c_char) -> Request>,
}

impl Api {
    /// Loads the SDK from `library`; the error names what's missing.
    // Each transmute's target is the `Api` field it fills, whose type is the C signature.
    #[allow(clippy::missing_transmute_annotations)]
    fn load(library: &str) -> Result<Api, String> {
        let name = CString::new(library).map_err(|e| e.to_string())?;
        // SAFETY: dlopen with a valid C string; a null result is handled.
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            // SAFETY: dlerror returns null or a C string describing the last dl error.
            let why = unsafe { dlerror() };
            let why = if why.is_null() {
                "unknown".into()
            } else {
                unsafe { CStr::from_ptr(why) }.to_string_lossy().into_owned()
            };
            return Err(format!(
                "can't load {library} ({why}); ship Meta's Platform SDK loader in the APK (lib/arm64-v8a)"
            ));
        }
        macro_rules! sym {
            ($n:literal) => {{
                let s = CString::new($n).unwrap();
                // SAFETY: lib is a live handle from dlopen; s is a valid C string.
                let p = unsafe { dlsym(lib, s.as_ptr()) };
                if p.is_null() {
                    return Err(format!("{library} has no {}", $n));
                }
                // SAFETY: the SDK exports this symbol with the C signature declared in `Api`.
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        macro_rules! opt {
            ($n:literal) => {{
                let s = CString::new($n).unwrap();
                // SAFETY: lib is a live handle from dlopen; s is a valid C string.
                let p = unsafe { dlsym(lib, s.as_ptr()) };
                // SAFETY: when present, the SDK exports this symbol with the declared C signature.
                (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, _>(p) })
            }};
        }
        Ok(Api {
            get_purchase: opt!("ovr_Message_GetPurchase"),
            purchase_str_id: opt!("ovr_Purchase_GetPurchaseStrID"),
            consume: opt!("ovr_IAP_ConsumePurchase"),
            init_android: sym!("ovr_PlatformInitializeAndroid"),
            is_viewer_entitled: sym!("ovr_Entitlement_GetIsViewerEntitled"),
            products_by_sku: sym!("ovr_IAP_GetProductsBySKU"),
            viewer_purchases: sym!("ovr_IAP_GetViewerPurchases"),
            checkout: sym!("ovr_IAP_LaunchCheckoutFlow"),
            pop_message: sym!("ovr_PopMessage"),
            free_message: sym!("ovr_FreeMessage"),
            request_id: sym!("ovr_Message_GetRequestID"),
            is_error: sym!("ovr_Message_IsError"),
            get_error: sym!("ovr_Message_GetError"),
            error_message: sym!("ovr_Error_GetMessage"),
            product_array: sym!("ovr_Message_GetProductArray"),
            product_array_size: sym!("ovr_ProductArray_GetSize"),
            product_array_get: sym!("ovr_ProductArray_GetElement"),
            product_sku: sym!("ovr_Product_GetSKU"),
            product_name: sym!("ovr_Product_GetName"),
            product_price: sym!("ovr_Product_GetFormattedPrice"),
            purchase_array: sym!("ovr_Message_GetPurchaseArray"),
            purchase_array_size: sym!("ovr_PurchaseArray_GetSize"),
            purchase_array_get: sym!("ovr_PurchaseArray_GetElement"),
            purchase_sku: sym!("ovr_Purchase_GetSKU"),
        })
    }
}

/// What a pending request was for.
#[derive(Clone, Debug, PartialEq)]
enum Pending {
    Entitlement,
    Products,
    Purchases { restored: bool },
    Checkout(String),
}

/// The Meta Platform SDK as a store.
pub struct MetaStore {
    api: Api,
    pending: BTreeMap<Request, Pending>,
}

fn text(p: *const c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

/// Gets the calling thread's `JNIEnv` from a `JavaVM*` through the JNI invocation interface
/// (`GetEnv`, else `AttachCurrentThread`).
///
/// # Safety
/// `vm` is a live `JavaVM*`.
#[allow(clippy::missing_transmute_annotations)]
unsafe fn jni_env(vm: *mut c_void) -> Option<*mut c_void> {
    type GetEnv = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, i32) -> i32;
    type Attach = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut c_void) -> i32;
    if vm.is_null() {
        return None;
    }
    // A JavaVM* points at its function table: reserved0..2, DestroyJavaVM, AttachCurrentThread,
    // DetachCurrentThread, GetEnv, ...
    let table = unsafe { *(vm as *const *const *const c_void) };
    let attach: Attach = unsafe { std::mem::transmute(*table.add(4)) };
    let get_env: GetEnv = unsafe { std::mem::transmute(*table.add(6)) };
    let mut env: *mut c_void = std::ptr::null_mut();
    const JNI_VERSION_1_6: i32 = 0x0001_0006;
    if unsafe { get_env(vm, &mut env, JNI_VERSION_1_6) } == 0 && !env.is_null() {
        return Some(env);
    }
    (unsafe { attach(vm, &mut env, std::ptr::null_mut()) } == 0 && !env.is_null()).then_some(env)
}

impl MetaStore {
    /// Initialises the SDK for `app_id` on the activity, and asks for the entitlement check the
    /// store requires before the game runs.
    ///
    /// # Safety
    /// `vm` and `activity` are the live `JavaVM*` and activity `jobject` of this process.
    pub unsafe fn init(app_id: &str, vm: *mut c_void, activity: *mut c_void) -> Result<MetaStore, String> {
        unsafe { Self::init_with("libovrplatformloader.so", app_id, vm, activity) }
    }

    unsafe fn init_with(
        library: &str,
        app_id: &str,
        vm: *mut c_void,
        activity: *mut c_void,
    ) -> Result<MetaStore, String> {
        let api = Api::load(library)?;
        let env = unsafe { jni_env(vm) }.ok_or("no JNI environment for the Meta Platform SDK")?;
        let id = CString::new(app_id).map_err(|e| e.to_string())?;
        // SAFETY: valid C string, live activity and env per the caller.
        let r = unsafe { (api.init_android)(id.as_ptr(), activity, env) };
        if r != 0 {
            return Err(format!("ovr_PlatformInitializeAndroid failed ({r}); check export.meta_app_id"));
        }
        let mut s = MetaStore { api, pending: BTreeMap::new() };
        // SAFETY: the SDK is initialised.
        let req = unsafe { (s.api.is_viewer_entitled)() };
        s.pending.insert(req, Pending::Entitlement);
        let req = unsafe { (s.api.viewer_purchases)() };
        s.pending.insert(req, Pending::Purchases { restored: false });
        Ok(s)
    }

    /// Turns one SDK message into a result, given what its request was for.
    fn translate(&self, kind: &Pending, msg: Handle) -> Option<StoreResult> {
        let api = &self.api;
        // SAFETY: `msg` is a live message from ovr_PopMessage, freed by the caller afterwards.
        unsafe {
            let error = (api.is_error)(msg).then(|| text((api.error_message)((api.get_error)(msg))));
            Some(match kind {
                Pending::Entitlement => StoreResult::Entitlement { entitled: error.is_none(), reason: error },
                Pending::Checkout(sku) => match error {
                    None => {
                        // The purchase id is the receipt a server checks with Meta's API.
                        let id = match (api.get_purchase, api.purchase_str_id) {
                            (Some(get), Some(str_id)) => Some(text(str_id(get(msg)))).filter(|s| !s.is_empty()),
                            _ => None,
                        };
                        StoreResult::Purchase {
                            product: sku.clone(),
                            result: "purchased".into(),
                            reason: None,
                            transaction: id.clone().map(|i| format!("{sku}|{i}")),
                            receipt: id,
                            store: "meta".into(),
                        }
                    }
                    Some(e) => StoreResult::Purchase {
                        product: sku.clone(),
                        result: if e.to_lowercase().contains("cancel") { "cancelled" } else { "failed" }.into(),
                        reason: Some(e),
                        transaction: None,
                        receipt: None,
                        store: "meta".into(),
                    },
                },
                Pending::Products => {
                    if let Some(e) = error {
                        log::warn!("Meta products: {e}");
                        return None;
                    }
                    let arr = (api.product_array)(msg);
                    let products = (0..(api.product_array_size)(arr))
                        .map(|i| {
                            let p = (api.product_array_get)(arr, i);
                            StoreProduct {
                                id: text((api.product_sku)(p)),
                                title: text((api.product_name)(p)),
                                price: text((api.product_price)(p)),
                                kind: String::new(),
                            }
                        })
                        .collect();
                    StoreResult::Products { products }
                }
                Pending::Purchases { restored } => {
                    if let Some(e) = error {
                        log::warn!("Meta purchases: {e}");
                        return None;
                    }
                    let arr = (api.purchase_array)(msg);
                    let owned = (0..(api.purchase_array_size)(arr))
                        .map(|i| text((api.purchase_sku)((api.purchase_array_get)(arr, i))))
                        .collect();
                    StoreResult::Owned { owned, restored: *restored }
                }
            })
        }
    }
}

impl StoreHost for MetaStore {
    fn submit(&mut self, request: &StoreRequest, products: &[String]) {
        // SAFETY: the SDK is initialised (MetaStore only exists after init).
        unsafe {
            match request {
                StoreRequest::Purchase(id) => {
                    let Ok(sku) = CString::new(id.as_str()) else { return };
                    let r = (self.api.checkout)(sku.as_ptr());
                    self.pending.insert(r, Pending::Checkout(id.clone()));
                }
                StoreRequest::Finish(t) => {
                    // Meta finishes a consumable by consuming its SKU (the transaction is
                    // `sku|purchase id`).
                    let sku = t.split('|').next().unwrap_or_default();
                    if let (Some(consume), Ok(sku)) = (self.api.consume, CString::new(sku)) {
                        consume(sku.as_ptr());
                    }
                }
                StoreRequest::Restore => {
                    let r = (self.api.viewer_purchases)();
                    self.pending.insert(r, Pending::Purchases { restored: true });
                }
                StoreRequest::Products => {
                    let skus: Vec<CString> = products.iter().filter_map(|p| CString::new(p.as_str()).ok()).collect();
                    let ptrs: Vec<*const c_char> = skus.iter().map(|s| s.as_ptr()).collect();
                    let r = (self.api.products_by_sku)(ptrs.as_ptr(), ptrs.len() as c_int);
                    self.pending.insert(r, Pending::Products);
                }
            }
        }
    }

    fn poll(&mut self) -> Vec<StoreResult> {
        let mut out = Vec::new();
        loop {
            // SAFETY: the SDK is initialised; each popped message is freed below.
            let msg = unsafe { (self.api.pop_message)() };
            if msg.is_null() {
                break;
            }
            let id = unsafe { (self.api.request_id)(msg) };
            if let Some(kind) = self.pending.remove(&id)
                && let Some(r) = self.translate(&kind, msg)
            {
                out.push(r);
            }
            unsafe { (self.api.free_message)(msg) };
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_sdk_is_a_clear_error() {
        // SAFETY: init_with fails at dlopen, before touching the (null) JNI pointers.
        let err = unsafe {
            MetaStore::init_with("libovrplatformloader-not-here.so", "123", std::ptr::null_mut(), std::ptr::null_mut())
        }
        .err()
        .unwrap();
        assert!(err.contains("ship Meta's Platform SDK loader"), "{err}");
    }
}
