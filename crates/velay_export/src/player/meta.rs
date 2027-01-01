//! The Meta Platform SDK on Quest: the entitlement check the Horizon
//! Store requires, product prices and in-app purchases, behind [`StoreHost`].
//!
//! The SDK's C API lives in `libovrplatformloader.so`, which the Quest build ships from Meta's
//! Platform SDK download; it is loaded at runtime with `dlopen`, so building Velay needs no SDK
//! and a game without `export.meta_app_id` never loads it. Requests are matched to replies by
//! their request id, so no message-type constants are hard-coded.

use super::auth::{AuthHost, AuthResult};
use super::store::{StoreHost, StoreResult};
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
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
    /// An error's code, to tell a network error from a refusal (optional, as above).
    error_code: Option<unsafe extern "C" fn(Handle) -> c_int>,
    /// Achievements (optional: a loader without them still sells).
    unlock_achievement: Option<unsafe extern "C" fn(*const c_char) -> Request>,
    /// The device's own record of durable purchases, for when the store can't be reached
    /// (optional, as above).
    viewer_purchases_cache: Option<unsafe extern "C" fn() -> Request>,
    /// The signed-in player's app-scoped id (`ovrID`, 0 while unknown; optional, as above).
    logged_in_user_id: Option<unsafe extern "C" fn() -> u64>,
    /// Proof of who is playing, for the game's server (all three, or no sign-in).
    proof: Option<ProofApi>,
    /// Inviting friends to this copy of the game (all, or none).
    invites: Option<InviteApi>,
    /// What an accepted invite launched the game with (both, or none).
    launch: Option<LaunchApi>,
}

struct ProofApi {
    ask: unsafe extern "C" fn() -> Request,
    get: unsafe extern "C" fn(Handle) -> Handle,
    nonce: unsafe extern "C" fn(Handle) -> *const c_char,
}

struct InviteApi {
    create: unsafe extern "C" fn() -> Handle,
    destroy: unsafe extern "C" fn(Handle),
    set_destination: unsafe extern "C" fn(Handle, *const c_char),
    set_lobby: unsafe extern "C" fn(Handle, *const c_char),
    set_message: unsafe extern "C" fn(Handle, *const c_char),
    set_joinable: unsafe extern "C" fn(Handle, bool),
    set: unsafe extern "C" fn(Handle) -> Request,
    options_create: unsafe extern "C" fn() -> Handle,
    options_destroy: unsafe extern "C" fn(Handle),
    panel: unsafe extern "C" fn(Handle) -> Request,
}

struct LaunchApi {
    details: unsafe extern "C" fn() -> Handle,
    message: unsafe extern "C" fn(Handle) -> *const c_char,
}

/// What is asked of the running [`MetaStore`] from elsewhere: every answer of the SDK's comes out
/// of one queue, which only the store reads.
enum Ask {
    Proof,
    Invite { connect: CString, destination: CString },
}

/// Empty until a store runs; then what it has been asked.
static ASKS: Mutex<Option<Vec<Ask>>> = Mutex::new(None);
/// Whether the running store can invite.
static CAN_INVITE: AtomicBool = AtomicBool::new(false);
/// Sign-ins answered since [`MetaAuth`] last looked.
static SIGNED_IN: Mutex<Vec<AuthResult>> = Mutex::new(Vec::new());

fn ask(what: Ask) -> bool {
    let mut asks = ASKS.lock().unwrap_or_else(|e| e.into_inner());
    asks.as_mut().map(|a| a.push(what)).is_some()
}

fn signed_in(result: Result<serde_json::Value, String>) {
    let (ok, credential, error) = match result {
        Ok(c) => (true, c, String::new()),
        Err(e) => (false, serde_json::Value::Null, e),
    };
    SIGNED_IN.lock().unwrap_or_else(|e| e.into_inner()).push(AuthResult {
        provider: "meta".into(),
        ok,
        credential,
        error,
    });
}

/// Opens the headset's invite panel; a friend who accepts gets `connect` as an `open_link` event.
/// `destination` is the API name of a destination set up in the store's dashboard. False when
/// there is no Platform SDK to do it, and the caller shares a link instead.
pub fn invite(connect: &str, destination: &str) -> bool {
    let (Ok(connect), Ok(destination)) = (CString::new(connect), CString::new(destination)) else { return false };
    CAN_INVITE.load(Ordering::Acquire) && ask(Ask::Invite { connect, destination })
}

/// Sign-in on a Quest (`velay_core::Auth`, provider `meta`): the player's app-scoped id and a
/// one-time nonce, which the game's server checks with Meta (`user_nonce_validate`).
pub struct MetaAuth {
    offered: bool,
}

impl AuthHost for MetaAuth {
    fn providers(&self) -> Vec<String> {
        if self.offered { vec!["meta".into()] } else { Vec::new() }
    }

    fn sign_in(&mut self, provider: &str) {
        if provider != "meta" || !self.offered || !ask(Ask::Proof) {
            signed_in(Err(format!("{provider} sign-in isn't available on this headset")));
        }
    }

    fn poll(&mut self) -> Vec<AuthResult> {
        std::mem::take(&mut *SIGNED_IN.lock().unwrap_or_else(|e| e.into_inner()))
    }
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
        // A set of functions that are only of use together.
        macro_rules! all {
            ($t:ident { $($f:ident: $n:literal),* $(,)? }) => {
                (|| Some($t { $($f: opt!($n)?),* }))()
            };
        }
        Ok(Api {
            proof: all!(ProofApi {
                ask: "ovr_User_GetUserProof",
                get: "ovr_Message_GetUserProof",
                nonce: "ovr_UserProof_GetNonce",
            }),
            invites: all!(InviteApi {
                create: "ovr_GroupPresenceOptions_Create",
                destroy: "ovr_GroupPresenceOptions_Destroy",
                set_destination: "ovr_GroupPresenceOptions_SetDestinationApiName",
                set_lobby: "ovr_GroupPresenceOptions_SetLobbySessionId",
                set_message: "ovr_GroupPresenceOptions_SetDeeplinkMessageOverride",
                set_joinable: "ovr_GroupPresenceOptions_SetIsJoinable",
                set: "ovr_GroupPresence_Set",
                options_create: "ovr_InviteOptions_Create",
                options_destroy: "ovr_InviteOptions_Destroy",
                panel: "ovr_GroupPresence_LaunchInvitePanel",
            }),
            launch: all!(LaunchApi {
                details: "ovr_ApplicationLifecycle_GetLaunchDetails",
                message: "ovr_LaunchDetails_GetDeeplinkMessage",
            }),
            get_purchase: opt!("ovr_Message_GetPurchase"),
            purchase_str_id: opt!("ovr_Purchase_GetPurchaseStrID"),
            consume: opt!("ovr_IAP_ConsumePurchase"),
            error_code: opt!("ovr_Error_GetCode"),
            unlock_achievement: opt!("ovr_Achievements_Unlock"),
            viewer_purchases_cache: opt!("ovr_IAP_GetViewerPurchasesDurableCache"),
            logged_in_user_id: opt!("ovr_GetLoggedInUserID"),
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
    /// `cached`: the device's record, asked because the store's own read failed.
    Purchases {
        restored: bool,
        cached: bool,
    },
    Checkout(String),
    Achievement(String),
    Proof,
    /// The player's presence is set to what the invite leads to; the panel opens once it is.
    Presence,
    InvitePanel,
}

/// The Meta Platform SDK as a store.
pub struct MetaStore {
    api: Api,
    pending: BTreeMap<Request, Pending>,
    check: EntitlementCheck,
    achievements: Achievements,
    reads: PurchaseReads,
    started: web_time::Instant,
    /// The player's app-scoped id ([`StoreHost::user`]), read once the entitlement check passes.
    user: String,
    /// The launch's own link has been read.
    launch_read: bool,
}

/// The Platform SDK's error code for a network error: it says nothing about the entitlement.
const NETWORK_ERROR: c_int = 3;
/// Meta wants the check made within 10 s of launch (VRC.Quest.Security.1); with no answer by
/// then the game goes on limited.
const ENTITLEMENT_TIMEOUT: f64 = 10.0;
/// Seconds between tries while limited by a timeout or a network error, and before an
/// achievement the store turned down goes again.
const RETRY_INTERVAL: f64 = 30.0;

/// The entitlement check's rules, apart from the SDK so they can be tested: asked at launch;
/// an answer without an error is entitled, a network error is limited and asked again, any
/// other error is a refusal; no answer in [`ENTITLEMENT_TIMEOUT`] is limited, asked again every
/// [`RETRY_INTERVAL`], and a late answer still counts. Entitled and refused are final.
#[derive(Debug, Default)]
struct EntitlementCheck {
    /// When the request in flight was made (seconds), if one is.
    asked_at: Option<f64>,
    /// The request in flight has been reported as timed out.
    timed_out: bool,
    retry_at: Option<f64>,
    settled: bool,
    entitled: bool,
}

impl EntitlementCheck {
    /// The request was made at `now`.
    fn asked(&mut self, now: f64) {
        self.asked_at = Some(now);
        self.timed_out = false;
        self.retry_at = None;
    }

    /// The SDK answered: `error` is its code and message.
    fn answer(&mut self, now: f64, error: Option<(c_int, String)>) -> Option<StoreResult> {
        if self.settled {
            return None;
        }
        self.asked_at = None;
        Some(match error {
            None => {
                self.settled = true;
                self.entitled = true;
                log::info!("Meta entitlement: entitled");
                StoreResult::Entitlement { entitled: true, limited: false, reason: None }
            }
            Some((NETWORK_ERROR, message)) => {
                log::warn!("Meta entitlement: a network error ({message}); trying again in {RETRY_INTERVAL} s");
                self.retry_at = Some(now + RETRY_INTERVAL);
                StoreResult::Entitlement { entitled: false, limited: true, reason: Some("network_error".into()) }
            }
            Some((code, message)) => {
                self.settled = true;
                log::error!("Meta entitlement: not entitled ({code}: {message})");
                StoreResult::Entitlement { entitled: false, limited: false, reason: Some("not_entitled".into()) }
            }
        })
    }

    /// The player is entitled (the only state achievements go out in).
    fn settled_entitled(&self) -> bool {
        self.settled && self.entitled
    }

    /// Time passing: a timeout to report, and whether to ask again now.
    fn tick(&mut self, now: f64) -> (Option<StoreResult>, bool) {
        if self.settled {
            return (None, false);
        }
        let mut report = None;
        if let Some(at) = self.asked_at
            && !self.timed_out
            && now - at >= ENTITLEMENT_TIMEOUT
        {
            log::warn!("Meta entitlement: no answer in {ENTITLEMENT_TIMEOUT} s; going on limited");
            self.timed_out = true;
            self.retry_at = Some(now + RETRY_INTERVAL);
            report = Some(StoreResult::Entitlement { entitled: false, limited: true, reason: Some("timeout".into()) });
        }
        let again = self.retry_at.is_some_and(|t| now >= t);
        (report, again)
    }
}

/// Achievements waiting for the store: sent one at a time once the player is entitled; one the
/// store turned down goes again after [`RETRY_INTERVAL`].
#[derive(Debug, Default)]
struct Achievements {
    queue: Vec<String>,
    sent: std::collections::BTreeSet<String>,
    in_flight: Option<String>,
    retry_at: Option<f64>,
}

impl Achievements {
    fn add(&mut self, id: &str) {
        if !id.is_empty()
            && !self.sent.contains(id)
            && self.in_flight.as_deref() != Some(id)
            && !self.queue.iter().any(|q| q == id)
        {
            self.queue.push(id.to_string());
        }
    }

    /// The next one to send now, if any.
    fn next(&mut self, now: f64, entitled: bool) -> Option<String> {
        if !entitled || self.in_flight.is_some() || self.retry_at.is_some_and(|t| now < t) || self.queue.is_empty() {
            return None;
        }
        self.retry_at = None;
        let id = self.queue.remove(0);
        self.in_flight = Some(id.clone());
        Some(id)
    }

    fn answered(&mut self, now: f64, id: &str, error: Option<String>) {
        if self.in_flight.as_deref() == Some(id) {
            self.in_flight = None;
        }
        match error {
            None => {
                log::info!("Meta achievement {id} unlocked");
                self.sent.insert(id.to_string());
            }
            Some(e) => {
                log::warn!("Meta achievement {id}: {e}; trying again in {RETRY_INTERVAL} s");
                self.queue.push(id.to_string());
                self.retry_at = Some(now + RETRY_INTERVAL);
            }
        }
    }
}

/// Reading what the player owns: the store is asked at launch; when it can't answer (offline),
/// the device's own record stands in and the store is asked again every [`RETRY_INTERVAL`] until
/// it answers, so a player who paid keeps what they bought offline and a refund or a purchase made
/// elsewhere still lands once they're back online.
#[derive(Debug, Default)]
struct PurchaseReads {
    /// The store has answered this run.
    listed: bool,
    retry_at: Option<f64>,
}

impl PurchaseReads {
    /// The store's own read failed at `now`.
    fn failed(&mut self, now: f64) {
        if !self.listed && self.retry_at.is_none() {
            self.retry_at = Some(now + RETRY_INTERVAL);
        }
    }

    /// The store answered.
    fn listed(&mut self) {
        self.listed = true;
        self.retry_at = None;
    }

    /// Whether to ask the store again now.
    fn due(&mut self, now: f64) -> bool {
        let due = self.retry_at.is_some_and(|t| now >= t);
        if due {
            self.retry_at = None;
        }
        due
    }
}

/// A Quest store that couldn't start (no loader, a failed init): it tells the game once that the
/// entitlement is limited, so the game goes on without the store, and sells nothing.
#[derive(Default)]
pub struct NoMetaStore {
    told: bool,
}

impl StoreHost for NoMetaStore {
    fn platform(&self) -> &'static str {
        "meta"
    }
    fn submit(&mut self, _request: &StoreRequest, _products: &[String]) {}
    fn poll(&mut self) -> Vec<StoreResult> {
        if std::mem::replace(&mut self.told, true) {
            return Vec::new();
        }
        vec![StoreResult::Entitlement { entitled: false, limited: true, reason: Some("init_failed".into()) }]
    }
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

/// Detaches the calling thread from Java, if anything attached it. A thread must do this before
/// it ends; nothing on it may use its `JNIEnv` afterwards.
#[cfg(all(target_os = "android", feature = "xr"))]
#[allow(clippy::missing_transmute_annotations)]
pub(super) fn detach_thread(vm: *mut c_void) {
    type Detach = unsafe extern "C" fn(*mut c_void) -> i32;
    if vm.is_null() {
        return;
    }
    // SAFETY: `vm` is the process's live `JavaVM*`, whose sixth entry is DetachCurrentThread (see
    // `jni_env`); on a thread that was never attached it does nothing.
    unsafe {
        let table = *(vm as *const *const *const c_void);
        let detach: Detach = std::mem::transmute(*table.add(5));
        detach(vm);
    }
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
        let mut s = MetaStore {
            api,
            pending: BTreeMap::new(),
            check: EntitlementCheck::default(),
            achievements: Achievements::default(),
            reads: PurchaseReads::default(),
            started: web_time::Instant::now(),
            user: String::new(),
            launch_read: false,
        };
        *ASKS.lock().unwrap_or_else(|e| e.into_inner()) = Some(Vec::new());
        CAN_INVITE.store(s.api.invites.is_some(), Ordering::Release);
        s.ask_entitlement();
        s.read_purchases(false);
        Ok(s)
    }

    /// Sign-in with this headset's account, for the session.
    pub fn auth(&self) -> MetaAuth {
        MetaAuth { offered: self.api.proof.is_some() && self.api.logged_in_user_id.is_some() }
    }

    /// Does what [`MetaAuth`] and [`invite`] asked since the last poll.
    fn answer_asks(&mut self) {
        let asks = match &mut *ASKS.lock().unwrap_or_else(|e| e.into_inner()) {
            Some(a) => std::mem::take(a),
            None => return,
        };
        for a in asks {
            match (a, &self.api.proof, &self.api.invites) {
                (Ask::Proof, Some(proof), _) => {
                    // SAFETY: the SDK is initialised.
                    let r = unsafe { (proof.ask)() };
                    self.pending.insert(r, Pending::Proof);
                }
                (Ask::Invite { connect, destination }, _, Some(i)) => {
                    // SAFETY: the SDK is initialised; the strings outlive the calls, which copy them,
                    // and the options are destroyed once sent.
                    let r = unsafe {
                        let o = (i.create)();
                        if !destination.is_empty() {
                            (i.set_destination)(o, destination.as_ptr());
                        }
                        (i.set_lobby)(o, connect.as_ptr());
                        (i.set_message)(o, connect.as_ptr());
                        (i.set_joinable)(o, true);
                        let r = (i.set)(o);
                        (i.destroy)(o);
                        r
                    };
                    self.pending.insert(r, Pending::Presence);
                }
                _ => {}
            }
        }
    }

    /// Opens the panel of friends to invite.
    fn open_invites(&mut self) {
        let Some(i) = &self.api.invites else { return };
        // SAFETY: the SDK is initialised; the options are destroyed once sent.
        let r = unsafe {
            let o = (i.options_create)();
            let r = (i.panel)(o);
            (i.options_destroy)(o);
            r
        };
        self.pending.insert(r, Pending::InvitePanel);
    }

    /// Asks the store what the player owns.
    fn read_purchases(&mut self, restored: bool) {
        // SAFETY: the SDK is initialised (MetaStore only exists after init).
        let req = unsafe { (self.api.viewer_purchases)() };
        self.pending.insert(req, Pending::Purchases { restored, cached: false });
    }

    /// The answer to a purchases read: the store's list, or the device's record. When the store
    /// can't be reached, the device's record is asked for instead (and the store again later).
    fn purchases(&mut self, msg: Handle, restored: bool, cached: bool) -> Option<StoreResult> {
        let now = self.now();
        let api = &self.api;
        // SAFETY: `msg` is a live message from ovr_PopMessage, freed by the caller afterwards.
        let error = unsafe { (api.is_error)(msg).then(|| text((api.error_message)((api.get_error)(msg)))) };
        let source = if cached { "the device's record" } else { "the store" };
        if let Some(e) = error {
            log::warn!("Meta purchases from {source}: {e}");
            if !cached {
                self.reads.failed(now);
                if let Some(read) = self.api.viewer_purchases_cache {
                    // SAFETY: the SDK is initialised.
                    let req = unsafe { read() };
                    self.pending.insert(req, Pending::Purchases { restored, cached: true });
                }
            }
            return None;
        }
        if !cached {
            self.reads.listed();
        }
        // SAFETY: as above; the array and its elements live as long as the message.
        let owned: Vec<String> = unsafe {
            let arr = (api.purchase_array)(msg);
            (0..(api.purchase_array_size)(arr))
                .map(|i| text((api.purchase_sku)((api.purchase_array_get)(arr, i))))
                .collect()
        };
        log::info!("Meta purchases from {source}: {} owned", owned.len());
        // The device's record without the purchase is no proof there was none to restore.
        let problem = (restored && cached).then(|| "failed".to_string());
        Some(StoreResult::Owned { owned, restored, cached, problem })
    }

    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn ask_entitlement(&mut self) {
        // SAFETY: the SDK is initialised (MetaStore only exists after init).
        let req = unsafe { (self.api.is_viewer_entitled)() };
        self.pending.insert(req, Pending::Entitlement);
        let now = self.now();
        self.check.asked(now);
    }

    /// Turns one SDK message into a result, given what its request was for.
    fn translate(&mut self, kind: &Pending, msg: Handle) -> Option<StoreResult> {
        if let Pending::Purchases { restored, cached } = *kind {
            return self.purchases(msg, restored, cached);
        }
        if *kind == Pending::Presence {
            // SAFETY: as below. A presence the SDK refused (an unknown destination) still has
            // friends to invite, but nowhere to bring them.
            let api = &self.api;
            let error = unsafe { (api.is_error)(msg).then(|| text((api.error_message)((api.get_error)(msg)))) };
            match error {
                Some(e) => log::warn!("Meta invite: {e}"),
                None => self.open_invites(),
            }
            return None;
        }
        let now = self.now();
        let api = &self.api;
        // SAFETY: `msg` is a live message from ovr_PopMessage, freed by the caller afterwards.
        unsafe {
            let error = (api.is_error)(msg).then(|| text((api.error_message)((api.get_error)(msg))));
            Some(match kind {
                Pending::Entitlement => {
                    let code = match (api.is_error)(msg) {
                        true => api.error_code.map_or(0, |code| code((api.get_error)(msg))),
                        false => 0,
                    };
                    return self.check.answer(now, error.map(|e| (code, e)));
                }
                Pending::Proof => {
                    signed_in(match (error, &api.proof, api.logged_in_user_id.map_or(0, |id| id())) {
                        (None, Some(proof), user) if user != 0 => {
                            let nonce = text((proof.nonce)((proof.get)(msg)));
                            Ok(serde_json::json!({"nonce": nonce, "user": user.to_string()}))
                        }
                        (Some(e), _, _) => Err(e),
                        _ => Err("Meta didn't say who is playing".into()),
                    });
                    return None;
                }
                Pending::InvitePanel => {
                    if let Some(e) = error {
                        log::warn!("Meta invite panel: {e}");
                    }
                    return None;
                }
                Pending::Achievement(id) => {
                    let id = id.clone();
                    self.achievements.answered(now, &id, error);
                    return None;
                }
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
                Pending::Purchases { .. } | Pending::Presence => unreachable!("answered above"),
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
                StoreRequest::Restore => self.read_purchases(true),
                StoreRequest::Products => {
                    let skus: Vec<CString> = products.iter().filter_map(|p| CString::new(p.as_str()).ok()).collect();
                    let ptrs: Vec<*const c_char> = skus.iter().map(|s| s.as_ptr()).collect();
                    let r = (self.api.products_by_sku)(ptrs.as_ptr(), ptrs.len() as c_int);
                    self.pending.insert(r, Pending::Products);
                }
                // Steam's alone.
                StoreRequest::Order { .. } => {}
            }
        }
    }

    fn platform(&self) -> &'static str {
        "meta"
    }

    fn user(&self) -> String {
        self.user.clone()
    }

    fn achievement(&mut self, id: &str) {
        if self.api.unlock_achievement.is_none() {
            log::warn!("Meta achievement {id}: this Platform SDK loader has no ovr_Achievements_Unlock");
            return;
        }
        self.achievements.add(id);
    }

    fn poll(&mut self) -> Vec<StoreResult> {
        let mut out = Vec::new();
        let now = self.now();
        self.answer_asks();
        // The invite this launch came from, once the SDK has had time to start.
        if !self.launch_read && self.check.settled_entitled() {
            self.launch_read = true;
            if let Some(l) = &self.api.launch {
                // SAFETY: the SDK is initialised; the details belong to it and the text is copied.
                let message = unsafe {
                    let d = (l.details)();
                    if d.is_null() { String::new() } else { text((l.message)(d)) }
                };
                super::links::push(message);
            }
        }
        let (report, again) = self.check.tick(now);
        out.extend(report);
        if again {
            self.ask_entitlement();
        }
        if self.reads.due(now) {
            self.read_purchases(false);
        }
        // Who is playing, once the store has let them in: the id Meta scopes to this app, which a
        // player quotes in a data-deletion request (and support needs for a refund).
        if self.user.is_empty()
            && self.check.settled_entitled()
            && let Some(read) = self.api.logged_in_user_id
        {
            // SAFETY: the SDK is initialised; the call only reads the signed-in user.
            let id = unsafe { read() };
            if id != 0 {
                self.user = id.to_string();
                log::info!("Meta: the player's app-scoped user id is {}", self.user);
            }
        }
        if let (Some(unlock), Some(id)) =
            (self.api.unlock_achievement, self.achievements.next(now, self.check.settled_entitled()))
            && let Ok(name) = CString::new(id.as_str())
        {
            // SAFETY: the SDK is initialised; `name` outlives the call.
            let r = unsafe { unlock(name.as_ptr()) };
            self.pending.insert(r, Pending::Achievement(id));
        }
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

    fn state(r: Option<StoreResult>) -> &'static str {
        match r {
            Some(StoreResult::Entitlement { entitled: true, .. }) => "entitled",
            Some(StoreResult::Entitlement { limited: true, .. }) => "limited",
            Some(StoreResult::Entitlement { .. }) => "refused",
            _ => "none",
        }
    }

    #[test]
    fn an_answer_without_an_error_is_entitled_and_final() {
        let mut c = EntitlementCheck::default();
        c.asked(0.0);
        assert_eq!(state(c.answer(1.0, None)), "entitled");
        assert!(c.settled_entitled());
        assert_eq!(c.tick(100.0), (None, false), "nothing more once settled");
        assert_eq!(state(c.answer(101.0, Some((7, "late".into())))), "none");
    }

    #[test]
    fn an_error_is_a_refusal_but_a_network_error_is_tried_again() {
        let mut c = EntitlementCheck::default();
        c.asked(0.0);
        assert_eq!(state(c.answer(1.0, Some((NETWORK_ERROR, "offline".into())))), "limited");
        assert!(!c.tick(30.0).1);
        assert!(c.tick(31.0).1, "asked again after {RETRY_INTERVAL} s");
        c.asked(31.0);
        assert_eq!(state(c.answer(32.0, Some((1, "not entitled".into())))), "refused");
        assert!(!c.settled_entitled());
        assert_eq!(c.tick(100.0), (None, false));
    }

    #[test]
    fn without_a_running_store_a_sign_in_says_so_and_an_invite_is_left_to_the_caller() {
        assert!(!invite("join:ABCD", "table"));
        let mut a = MetaAuth { offered: false };
        assert!(a.providers().is_empty());
        a.sign_in("meta");
        let r = a.poll().pop().unwrap();
        assert!(!r.ok && r.error.contains("isn't available"), "{}", r.error);
    }

    #[test]
    fn no_answer_in_ten_seconds_is_limited_and_a_late_one_still_counts() {
        let mut c = EntitlementCheck::default();
        c.asked(0.0);
        assert_eq!(c.tick(9.9).0, None);
        assert_eq!(state(c.tick(10.0).0), "limited");
        assert_eq!(c.tick(11.0).0, None, "said once");
        assert_eq!(state(c.answer(12.0, None)), "entitled");
        assert_eq!(c.tick(45.0), (None, false), "and no retry once it came");
    }

    #[test]
    fn achievements_wait_for_the_entitlement_and_go_one_at_a_time() {
        let mut a = Achievements::default();
        a.add("RUNG_10");
        a.add("RUNG_10");
        a.add("RUNG_EASY");
        assert_eq!(a.next(0.0, false), None, "not before the player is entitled");
        assert_eq!(a.next(0.0, true).as_deref(), Some("RUNG_10"));
        assert_eq!(a.next(0.0, true), None, "one in flight at a time");
        a.answered(1.0, "RUNG_10", None);
        a.add("RUNG_10");
        assert_eq!(a.next(1.0, true).as_deref(), Some("RUNG_EASY"), "an unlocked one isn't sent again");
        a.answered(2.0, "RUNG_EASY", Some("busy".into()));
        assert_eq!(a.next(3.0, true), None, "a refused one waits");
        assert_eq!(a.next(32.0, true).as_deref(), Some("RUNG_EASY"));
    }

    #[test]
    fn an_unreachable_store_is_asked_again_until_it_answers() {
        let mut r = PurchaseReads::default();
        r.failed(1.0);
        assert!(!r.due(30.0));
        assert!(r.due(31.0), "asked again after RETRY_INTERVAL");
        assert!(!r.due(32.0), "once");
        r.failed(31.5);
        r.failed(40.0);
        assert!(!r.due(61.0), "one retry at a time, from the first failure");
        assert!(r.due(61.5));
        r.failed(70.0);
        r.listed();
        assert!(!r.due(1000.0), "an answer ends the retries");
        r.failed(1001.0);
        assert!(!r.due(2000.0), "a later failure after an answer isn't retried");
    }

    #[test]
    fn a_store_that_could_not_start_says_limited_once() {
        let mut s = NoMetaStore::default();
        assert_eq!(state(s.poll().pop()), "limited");
        assert!(s.poll().is_empty());
    }
}
