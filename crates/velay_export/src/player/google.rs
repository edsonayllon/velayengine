//! Google sign-in on Android (`velay_core::Auth`, provider `google`), through the framework's
//! Credential Manager, or Play services before Android 14. The Java half (`dev.velay.VelayAuth`, compiled into the APK by
//! `velay export android` when `export.sign_in` has `google`) shows the account sheet and calls
//! back into [`result`] with the ID token, which the game's server verifies for
//! `export.google_client_id`.

use super::auth::{AuthHost, AuthResult};
use jni_sys::{JNIEnv, JNINativeMethod, JavaVM, jboolean, jclass, jobject, jstring, jvalue};
use std::ffi::{CStr, CString, c_void};
use std::sync::Mutex;

/// What the Java callback delivered since the last poll.
static RESULTS: Mutex<Vec<AuthResult>> = Mutex::new(Vec::new());

/// `VelayAuth.result(ok, token, error)`, called by Java on the main thread.
extern "system" fn result(env: *mut JNIEnv, _class: jclass, ok: jboolean, token: jstring, error: jstring) {
    // SAFETY: called by the JVM with a live env and (possibly null) string refs.
    let text = |s: jstring| unsafe { java_string(env, s) };
    let r = AuthResult {
        provider: "google".into(),
        ok: ok != 0,
        credential: serde_json::json!({"token": text(token)}),
        error: text(error),
    };
    RESULTS.lock().unwrap_or_else(|e| e.into_inner()).push(r);
}

/// A Java string as Rust (empty for null).
///
/// # Safety
/// `env` is live on this thread; `s` is null or a live `jstring`.
unsafe fn java_string(env: *mut JNIEnv, s: jstring) -> String {
    if s.is_null() {
        return String::new();
    }
    let f = unsafe { &**env };
    let p = unsafe { (f.GetStringUTFChars.unwrap())(env, s, std::ptr::null_mut()) };
    if p.is_null() {
        return String::new();
    }
    let out = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { (f.ReleaseStringUTFChars.unwrap())(env, s, p) };
    out
}

/// Google sign-in for this activity.
pub struct GoogleAuth {
    vm: *mut JavaVM,
    activity: jobject,
    client_id: String,
    /// The Java class, once loaded and its native method registered (a global ref).
    class: Option<jclass>,
}

// SAFETY: the VM pointer and the activity's global ref are valid on any thread that attaches.
unsafe impl Send for GoogleAuth {}

impl GoogleAuth {
    /// `vm` and `activity` come from the running NativeActivity (`AndroidApp`).
    pub fn new(vm: *mut c_void, activity: *mut c_void, client_id: String) -> GoogleAuth {
        GoogleAuth { vm: vm.cast(), activity: activity.cast(), client_id, class: None }
    }

    /// Attaches this thread and returns its env.
    fn env(&self) -> Option<*mut JNIEnv> {
        let mut env: *mut c_void = std::ptr::null_mut();
        // SAFETY: `vm` is the live JavaVM of this process.
        let f = unsafe { &**self.vm };
        let ok = unsafe { (f.AttachCurrentThread.unwrap())(self.vm, &mut env, std::ptr::null_mut()) } == 0;
        (ok && !env.is_null()).then_some(env.cast())
    }

    /// Loads `dev.velay.VelayAuth` through the activity's class loader (the native thread's own
    /// loader can't see app classes) and registers its native `result`.
    fn class(&mut self, env: *mut JNIEnv) -> Result<jclass, String> {
        if let Some(c) = self.class {
            return Ok(c);
        }
        // SAFETY: env is attached; every ref passed is live; method ids come from these classes.
        unsafe {
            let f = &**env;
            let cs = |s: &str| CString::new(s).unwrap();
            let activity_class = (f.GetObjectClass.unwrap())(env, self.activity);
            let get_loader = (f.GetMethodID.unwrap())(
                env,
                activity_class,
                cs("getClassLoader").as_ptr(),
                cs("()Ljava/lang/ClassLoader;").as_ptr(),
            );
            let loader = (f.CallObjectMethodA.unwrap())(env, self.activity, get_loader, std::ptr::null());
            let loader_class = (f.GetObjectClass.unwrap())(env, loader);
            let load = (f.GetMethodID.unwrap())(
                env,
                loader_class,
                cs("loadClass").as_ptr(),
                cs("(Ljava/lang/String;)Ljava/lang/Class;").as_ptr(),
            );
            let name = (f.NewStringUTF.unwrap())(env, cs("dev.velay.VelayAuth").as_ptr());
            let args = [jvalue { l: name }];
            let class = (f.CallObjectMethodA.unwrap())(env, loader, load, args.as_ptr());
            if (f.ExceptionCheck.unwrap())(env) != 0 || class.is_null() {
                (f.ExceptionClear.unwrap())(env);
                return Err("this build has no Google sign-in (add \"google\" to export.sign_in)".into());
            }
            let (n, sig) = (cs("result"), cs("(ZLjava/lang/String;Ljava/lang/String;)V"));
            let method = JNINativeMethod {
                name: n.as_ptr() as *mut _,
                signature: sig.as_ptr() as *mut _,
                fnPtr: result as *mut c_void,
            };
            if (f.RegisterNatives.unwrap())(env, class, &method, 1) != 0 {
                (f.ExceptionClear.unwrap())(env);
                return Err("couldn't register the sign-in callback".into());
            }
            let global = (f.NewGlobalRef.unwrap())(env, class);
            self.class = Some(global);
            Ok(global)
        }
    }

    fn start(&mut self) -> Result<(), String> {
        let env = self.env().ok_or("couldn't attach to the Java VM")?;
        let class = self.class(env)?;
        // SAFETY: as in `class`; the static method takes (Activity, String).
        unsafe {
            let f = &**env;
            let (n, sig) =
                (CString::new("signIn").unwrap(), CString::new("(Landroid/app/Activity;Ljava/lang/String;)V").unwrap());
            let sign_in = (f.GetStaticMethodID.unwrap())(env, class, n.as_ptr(), sig.as_ptr());
            let id = CString::new(self.client_id.as_str()).map_err(|e| e.to_string())?;
            let args = [jvalue { l: self.activity }, jvalue { l: (f.NewStringUTF.unwrap())(env, id.as_ptr()) }];
            (f.CallStaticVoidMethodA.unwrap())(env, class, sign_in, args.as_ptr());
            if (f.ExceptionCheck.unwrap())(env) != 0 {
                (f.ExceptionDescribe.unwrap())(env);
                (f.ExceptionClear.unwrap())(env);
                return Err("Google sign-in failed to start (see logcat)".into());
            }
        }
        Ok(())
    }
}

impl AuthHost for GoogleAuth {
    fn providers(&self) -> Vec<String> {
        vec!["google".into()]
    }

    fn sign_in(&mut self, provider: &str) {
        let started = if provider == "google" {
            self.start()
        } else {
            Err(format!("{provider} sign-in isn't available on Android"))
        };
        if let Err(error) = started {
            RESULTS.lock().unwrap_or_else(|e| e.into_inner()).push(AuthResult {
                provider: provider.into(),
                ok: false,
                credential: serde_json::Value::Null,
                error,
            });
        }
    }

    fn poll(&mut self) -> Vec<AuthResult> {
        std::mem::take(&mut *RESULTS.lock().unwrap_or_else(|e| e.into_inner()))
    }
}
