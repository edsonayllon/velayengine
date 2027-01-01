//! Google Play's store ([`velay_core::Store`], platform `google_play`) on an Android phone whose
//! export turned on `export.play_billing`. The Java half (`dev.velay.VelayBilling`) talks to
//! Play's billing library and calls back into [`result`] with this crate's own [`StoreResult`]s.

use super::store::{StoreHost, StoreResult};
use jni_sys::{JNIEnv, JNINativeMethod, jclass, jobject, jstring, jvalue};
use std::ffi::{CString, c_void};
use std::sync::Mutex;
use velay_core::{StoreProduct, StoreRequest};
use velay_platform::java::{self, Java};

const CLASS: &str = "dev.velay.VelayBilling";

/// What the Java callback delivered since the last poll.
static RESULTS: Mutex<Vec<StoreResult>> = Mutex::new(Vec::new());

/// `VelayBilling.result(json)`, called by Java on the main thread.
extern "system" fn result(env: *mut JNIEnv, _class: jclass, json: jstring) {
    // SAFETY: called by the JVM with this thread's live env and a live string.
    let text = unsafe { Java::from_env(env) }.text(json);
    match serde_json::from_str(&text) {
        Ok(r) => RESULTS.lock().unwrap_or_else(|e| e.into_inner()).push(r),
        Err(e) => log::warn!("unknown Google Play result ({e}): {text}"),
    }
}

/// Google Play's store for the running activity.
#[derive(Default)]
pub struct PlayStore {
    /// The products bought once and kept (an unlock), a line each: Play wants those acknowledged,
    /// where a consumable is used up.
    kept: String,
}

impl PlayStore {
    /// Connects to Play. `activity` is the running activity's global reference.
    pub fn start(activity: *mut c_void) -> Result<PlayStore, String> {
        java::with(|j| {
            let class = j
                .app_class(CLASS)
                .map_err(|e| format!("this build has no Google Play billing (set export.play_billing): {e}"))?;
            let (name, sig) = (CString::new("result").unwrap(), CString::new("(Ljava/lang/String;)V").unwrap());
            let method = JNINativeMethod {
                name: name.as_ptr() as *mut _,
                signature: sig.as_ptr() as *mut _,
                fnPtr: result as *mut c_void,
            };
            // SAFETY: a live env and class; `result` matches the signature it's registered under.
            unsafe { ((**j.env()).RegisterNatives.unwrap())(j.env(), class, &method, 1) };
            j.check("registering the billing callback")?;
            let activity = [jvalue { l: activity as jobject }];
            j.run_static(class, "start", "(Landroid/app/Activity;)V", &activity)
        })?;
        Ok(PlayStore::default())
    }

    /// Calls a static method that takes `args`, all strings.
    fn tell(&self, method: &str, args: &[&str]) -> Result<(), String> {
        java::with(|j| {
            let class = j.app_class(CLASS)?;
            let args = args.iter().map(|a| Ok(jvalue { l: j.string(a)? })).collect::<java::Result<Vec<_>>>()?;
            j.run_static(class, method, &format!("({})V", "Ljava/lang/String;".repeat(args.len())), &args)
        })
    }
}

impl StoreHost for PlayStore {
    fn submit(&mut self, request: &StoreRequest, products: &[String]) {
        let told = match request {
            StoreRequest::Products => self.tell("products", &[&products.join("\n"), &self.kept]),
            StoreRequest::Purchase(id) => self.tell("buy", &[id]),
            StoreRequest::Finish(token) => self.tell("finish", &[token]),
            StoreRequest::Restore => self.tell("restore", &[]),
            // Steam's alone.
            StoreRequest::Order { .. } => Ok(()),
        };
        if let Err(e) = told {
            log::warn!("Google Play: {e}");
            if let StoreRequest::Purchase(id) = request {
                RESULTS.lock().unwrap_or_else(|e| e.into_inner()).push(StoreResult::Purchase {
                    product: id.clone(),
                    result: "failed".into(),
                    reason: Some(e),
                    transaction: None,
                    receipt: None,
                    store: "google_play".into(),
                });
            }
        }
    }

    fn selling(&mut self, products: &[StoreProduct]) {
        let kept = products.iter().filter(|p| p.kind != "consumable").map(|p| p.id.as_str());
        self.kept = kept.collect::<Vec<_>>().join("\n");
    }

    fn poll(&mut self) -> Vec<StoreResult> {
        std::mem::take(&mut *RESULTS.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn platform(&self) -> &'static str {
        "google_play"
    }
}
