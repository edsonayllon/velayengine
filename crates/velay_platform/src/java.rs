//! Calls into Android's Java from the game's own threads: what [`crate::handoff`] and the player
//! need of the system that the NDK has no function for. Everything a call makes is freed when it
//! returns, and a Java exception becomes an error, never a crash.

use jni_sys::{JNI_VERSION_1_6, JNIEnv, JavaVM, jclass, jint, jobject, jvalue};
use std::ffi::{CStr, CString, c_void};

/// A thread's way into Java, for the length of one [`with`].
pub struct Java {
    env: *mut JNIEnv,
}

/// What a Java call can go wrong with, in words for the log.
pub type Result<T> = std::result::Result<T, String>;

/// The app's own `Context` (not an activity).
pub fn context() -> jobject {
    ndk_context::android_context().context().cast()
}

/// Runs `f` with this thread attached to Java. Objects it makes are freed afterwards, so none may
/// be returned.
pub fn with<T>(f: impl FnOnce(&Java) -> Result<T>) -> Result<T> {
    let vm: *mut JavaVM = ndk_context::android_context().vm().cast();
    let mut env: *mut c_void = std::ptr::null_mut();
    // SAFETY: `vm` is this process's live JavaVM; attaching an attached thread does nothing.
    let java = unsafe {
        let t = &**vm;
        if (t.GetEnv.unwrap())(vm, &mut env, JNI_VERSION_1_6) != 0
            && (t.AttachCurrentThread.unwrap())(vm, &mut env, std::ptr::null_mut()) != 0
        {
            return Err("couldn't attach to the Java VM".into());
        }
        let java = Java { env: env.cast() };
        // A thread Java didn't start frees its local references only when it says so.
        if (java.f().PushLocalFrame.unwrap())(java.env, 32) != 0 {
            java.check("PushLocalFrame")?;
        }
        java
    };
    let out = f(&java);
    // SAFETY: pops the frame pushed above.
    unsafe { (java.f().PopLocalFrame.unwrap())(java.env, std::ptr::null_mut()) };
    out
}

fn c(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| format!("{s:?} has a zero byte"))
}

impl Java {
    /// A callback's way in, on the thread and with the env Java called it with.
    ///
    /// # Safety
    /// `env` is the calling thread's live env, and the value isn't kept past the callback.
    pub unsafe fn from_env(env: *mut JNIEnv) -> Java {
        Java { env }
    }

    fn f(&self) -> &jni_sys::JNINativeInterface_ {
        // SAFETY: a live env points at its function table.
        unsafe { &**self.env }
    }

    /// Calls a method that answers yes or no.
    pub fn ask(&self, on: jobject, name: &str, sig: &str, args: &[jvalue]) -> Result<bool> {
        if on.is_null() {
            return Err(format!("nothing to call {name} on"));
        }
        let (n, s) = (c(name)?, c(sig)?);
        // SAFETY: as in `new`.
        unsafe {
            let class = (self.f().GetObjectClass.unwrap())(self.env, on);
            let id = (self.f().GetMethodID.unwrap())(self.env, class, n.as_ptr(), s.as_ptr());
            self.check(name)?;
            let yes = (self.f().CallBooleanMethodA.unwrap())(self.env, on, id, args.as_ptr());
            self.check(name)?;
            Ok(yes != 0)
        }
    }

    /// The raw env, for a caller that registers natives.
    pub fn env(&self) -> *mut JNIEnv {
        self.env
    }

    /// Turns a pending exception into an error naming `what`.
    pub fn check(&self, what: &str) -> Result<()> {
        // SAFETY: the env is attached to this thread.
        unsafe {
            if (self.f().ExceptionCheck.unwrap())(self.env) == 0 {
                return Ok(());
            }
            (self.f().ExceptionDescribe.unwrap())(self.env);
            (self.f().ExceptionClear.unwrap())(self.env);
        }
        Err(format!("{what} threw (see logcat)"))
    }

    /// A Java string.
    pub fn string(&self, s: &str) -> Result<jobject> {
        // By UTF-16: the other way in takes Java's own UTF-8, which has no plain emoji.
        let units: Vec<u16> = s.encode_utf16().collect();
        // SAFETY: the pointer and length are of a live buffer, which is copied.
        let r = unsafe { (self.f().NewString.unwrap())(self.env, units.as_ptr(), units.len() as jint) };
        self.check("NewString")?;
        Ok(r)
    }

    /// A Java string as Rust's; empty for null.
    pub fn text(&self, s: jobject) -> String {
        if s.is_null() {
            return String::new();
        }
        // SAFETY: `s` is a live string; the characters are released after the copy.
        unsafe {
            let p = (self.f().GetStringUTFChars.unwrap())(self.env, s, std::ptr::null_mut());
            if p.is_null() {
                return String::new();
            }
            let out = CStr::from_ptr(p).to_string_lossy().into_owned();
            (self.f().ReleaseStringUTFChars.unwrap())(self.env, s, p);
            out
        }
    }

    /// One of the system's classes (`android/content/Intent`).
    pub fn class(&self, name: &str) -> Result<jclass> {
        let n = c(name)?;
        // SAFETY: a valid C string.
        let r = unsafe { (self.f().FindClass.unwrap())(self.env, n.as_ptr()) };
        self.check(name)?;
        Ok(r)
    }

    /// One of the game's own classes (`dev.velay.VelayBilling`), through the app's class loader:
    /// a thread Java didn't start can't see them by [`Java::class`].
    pub fn app_class(&self, name: &str) -> Result<jclass> {
        let loader = self.call(context(), "getClassLoader", "()Ljava/lang/ClassLoader;", &[])?;
        self.call(loader, "loadClass", "(Ljava/lang/String;)Ljava/lang/Class;", &[jvalue { l: self.string(name)? }])
    }

    /// `new class(args)`, for the constructor of signature `sig`.
    pub fn new(&self, class: jclass, sig: &str, args: &[jvalue]) -> Result<jobject> {
        let (n, s) = (c("<init>")?, c(sig)?);
        // SAFETY: the id comes from this class; `args` match `sig`, as the caller wrote both.
        unsafe {
            let id = (self.f().GetMethodID.unwrap())(self.env, class, n.as_ptr(), s.as_ptr());
            self.check(sig)?;
            let r = (self.f().NewObjectA.unwrap())(self.env, class, id, args.as_ptr());
            self.check("a constructor")?;
            Ok(r)
        }
    }

    /// Calls a method that returns an object.
    pub fn call(&self, on: jobject, name: &str, sig: &str, args: &[jvalue]) -> Result<jobject> {
        if on.is_null() {
            return Err(format!("nothing to call {name} on"));
        }
        let (n, s) = (c(name)?, c(sig)?);
        // SAFETY: as in `new`.
        unsafe {
            let class = (self.f().GetObjectClass.unwrap())(self.env, on);
            let id = (self.f().GetMethodID.unwrap())(self.env, class, n.as_ptr(), s.as_ptr());
            self.check(name)?;
            let r = (self.f().CallObjectMethodA.unwrap())(self.env, on, id, args.as_ptr());
            self.check(name)?;
            Ok(r)
        }
    }

    /// Calls a method that returns nothing.
    pub fn run(&self, on: jobject, name: &str, sig: &str, args: &[jvalue]) -> Result<()> {
        if on.is_null() {
            return Err(format!("nothing to call {name} on"));
        }
        let (n, s) = (c(name)?, c(sig)?);
        // SAFETY: as in `new`.
        unsafe {
            let class = (self.f().GetObjectClass.unwrap())(self.env, on);
            let id = (self.f().GetMethodID.unwrap())(self.env, class, n.as_ptr(), s.as_ptr());
            self.check(name)?;
            (self.f().CallVoidMethodA.unwrap())(self.env, on, id, args.as_ptr());
        }
        self.check(name)
    }

    /// Calls a static method that returns an object.
    pub fn call_static(&self, class: jclass, name: &str, sig: &str, args: &[jvalue]) -> Result<jobject> {
        let (n, s) = (c(name)?, c(sig)?);
        // SAFETY: as in `new`.
        unsafe {
            let id = (self.f().GetStaticMethodID.unwrap())(self.env, class, n.as_ptr(), s.as_ptr());
            self.check(name)?;
            let r = (self.f().CallStaticObjectMethodA.unwrap())(self.env, class, id, args.as_ptr());
            self.check(name)?;
            Ok(r)
        }
    }

    /// Calls a static method that returns nothing.
    pub fn run_static(&self, class: jclass, name: &str, sig: &str, args: &[jvalue]) -> Result<()> {
        let (n, s) = (c(name)?, c(sig)?);
        // SAFETY: as in `new`.
        unsafe {
            let id = (self.f().GetStaticMethodID.unwrap())(self.env, class, n.as_ptr(), s.as_ptr());
            self.check(name)?;
            (self.f().CallStaticVoidMethodA.unwrap())(self.env, class, id, args.as_ptr());
        }
        self.check(name)
    }
}
