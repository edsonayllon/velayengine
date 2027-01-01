//! Google's part of an Android phone's build: the libraries its sign-in and Play's purchases stand on,
//! each file pinned by content, and the app bundle (`.aab`), which is what Play takes for a new app.

use super::android::sha256;
use crate::util::{self, mins};
use crate::{Ctx, Target};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Which of the two a library is there for.
#[derive(Clone, Copy, PartialEq)]
enum For {
    Billing,
    SignIn,
    Both,
}
use For::{Billing, Both, SignIn};

/// One published file.
struct Library {
    group: &'static str,
    name: &'static str,
    version: &'static str,
    /// `aar` (classes and resources) or `jar`.
    kind: &'static str,
    /// The package whose `R` class its code reads, or nothing when it has no resources.
    resources: &'static str,
    for_: For,
    sha256: &'static str,
}

/// Google's Play Billing library.
const BILLING_VERSION: &str = "8.3.0";

/// The billing library, Play services' sign-in, and what they need, as their published dependencies
/// name them (the newest of each that any of them asks for). To move to a newer one, resolve both
/// `.pom`s together the same way, and bring the manifest parts below up to date with the
/// `AndroidManifest.xml` of each file.
#[rustfmt::skip]
const LIBRARIES: &[Library] = &[
    Library { group: "androidx.activity", name: "activity", version: "1.5.1", kind: "aar", resources: "androidx.activity", for_: Both, sha256: "4b04b42d2c1f81c02faf0f7b6e9cc9fede10fdee8f66136cd4b99f88e8f48c0f" },
    Library { group: "androidx.annotation", name: "annotation", version: "1.3.0", kind: "jar", resources: "", for_: Both, sha256: "97dc45afefe3a1e421da42b8b6e9f90491477c45fc6178203e3a5e8a05ee8553" },
    Library { group: "androidx.annotation", name: "annotation-experimental", version: "1.1.0", kind: "aar", resources: "", for_: Both, sha256: "0157de61a2064047896a058080f3fd67ba57ad9a94857b3f7a363660243e3f90" },
    Library { group: "androidx.arch.core", name: "core-common", version: "2.1.0", kind: "jar", resources: "", for_: Both, sha256: "fe1237bf029d063e7f29fe39aeaf73ef74c8b0a3658486fc29d3c54326653889" },
    Library { group: "androidx.arch.core", name: "core-runtime", version: "2.1.0", kind: "aar", resources: "", for_: Both, sha256: "dd77615bd3dd275afb11b62df25bae46b10b4a117cd37943af45bdcbf8755852" },
    Library { group: "androidx.collection", name: "collection", version: "1.1.0", kind: "jar", resources: "", for_: Both, sha256: "632a0e5407461de774409352940e292a291037724207a787820c77daf7d33b72" },
    Library { group: "androidx.concurrent", name: "concurrent-futures", version: "1.0.0", kind: "jar", resources: "", for_: Both, sha256: "5595a40e278a7b39fa78a09490e3d7f3faa95c7b01447148bd38b5ade0605c35" },
    Library { group: "androidx.core", name: "core", version: "1.8.0", kind: "aar", resources: "androidx.core", for_: Both, sha256: "48c64a15ec3eb11bfb33339e5ceb70ec7f821bd2dfa2eb8675ebd5353317e792" },
    Library { group: "androidx.core", name: "core-ktx", version: "1.2.0", kind: "aar", resources: "androidx.core.ktx", for_: Both, sha256: "dcb74d510d552b35eff73b0dd27b829649535f3902e5b5a1f26040383c10a940" },
    Library { group: "androidx.customview", name: "customview", version: "1.0.0", kind: "aar", resources: "androidx.customview", for_: Both, sha256: "20e5b8f6526a34595a604f56718da81167c0b40a7a94a57daa355663f2594df2" },
    Library { group: "androidx.fragment", name: "fragment", version: "1.5.7", kind: "aar", resources: "androidx.fragment", for_: Both, sha256: "59c74110b99378885ed06242f8a26da305ea4dca53ed60163540dd0e2e3c6675" },
    Library { group: "androidx.lifecycle", name: "lifecycle-common", version: "2.5.1", kind: "jar", resources: "", for_: Both, sha256: "20ad1520f625cf455e6afd7290988306d3a9886efa993e0860fbabf4bb3f7bda" },
    Library { group: "androidx.lifecycle", name: "lifecycle-livedata-core", version: "2.5.1", kind: "aar", resources: "", for_: Both, sha256: "ee792103ca248bfaf150c45a93871e4cf7e8cebab990e0f62f7de5d4ff2f209f" },
    Library { group: "androidx.lifecycle", name: "lifecycle-runtime", version: "2.5.1", kind: "aar", resources: "androidx.lifecycle.runtime", for_: Both, sha256: "33b0d73dc2f028fceb3599bacabe563c3db6d26f3513d889595863536a4ac8c0" },
    Library { group: "androidx.lifecycle", name: "lifecycle-viewmodel", version: "2.5.1", kind: "aar", resources: "androidx.lifecycle.viewmodel", for_: Both, sha256: "14a27d5fb8a1436b1b7dec18bebaa66c830cdbbc8e28a81ce5f85b7c33b3ae9d" },
    Library { group: "androidx.lifecycle", name: "lifecycle-viewmodel-savedstate", version: "2.5.1", kind: "aar", resources: "", for_: Both, sha256: "8481141f97f0e6213dd33fcc89a784c4bd11a6ff7d4779a1cf6a0e9fbdbf24e0" },
    Library { group: "androidx.loader", name: "loader", version: "1.1.0", kind: "aar", resources: "androidx.loader", for_: Both, sha256: "a83b597cd2409dc177f7f932f7c4082ef7b5508b69b6c4ba71607e75dbd99971" },
    Library { group: "androidx.savedstate", name: "savedstate", version: "1.2.0", kind: "aar", resources: "androidx.savedstate", for_: Both, sha256: "2de528d6898e95ef020d22d9ffdf9d1f77cbdd93f92d39dfaa5d5c43b0c311c8" },
    Library { group: "androidx.tracing", name: "tracing", version: "1.0.0", kind: "aar", resources: "", for_: Both, sha256: "07b8b6139665b884a162eccf97891ca50f7f56831233bf25168ae04f7b568612" },
    Library { group: "androidx.versionedparcelable", name: "versionedparcelable", version: "1.1.1", kind: "aar", resources: "", for_: Both, sha256: "57e8d93260d18d5b9007c9eed3c64ad159de90c8609ebfc74a347cbd514535a4" },
    Library { group: "androidx.viewpager", name: "viewpager", version: "1.0.0", kind: "aar", resources: "androidx.viewpager", for_: Both, sha256: "147af4e14a1984010d8f155e5e19d781f03c1d70dfed02a8e0d18428b8fc8682" },
    Library { group: "com.android.billingclient", name: "billing", version: "8.3.0", kind: "aar", resources: "com.android.billingclient", for_: Billing, sha256: "9810b5cd47e20bc82b354f3583c9d3bf7c42b33e64e192dce0495d036a85f505" },
    Library { group: "com.google.android.datatransport", name: "transport-api", version: "3.0.0", kind: "aar", resources: "", for_: Billing, sha256: "4e6983c0703b357df6f1c6ceacb1b5dfc2c5006a789c799fec2298b2b5337466" },
    Library { group: "com.google.android.datatransport", name: "transport-backend-cct", version: "3.1.8", kind: "aar", resources: "", for_: Billing, sha256: "e17edd1ef7fd475c90baa4e39422332f27087d34bcb46cb48ce86af9a54a612e" },
    Library { group: "com.google.android.datatransport", name: "transport-runtime", version: "3.1.8", kind: "aar", resources: "", for_: Billing, sha256: "cb9353ef1791ae17097d878ca711e25a9c32cec9042adc49b00cadfee1a7290b" },
    Library { group: "com.google.android.gms", name: "play-services-auth", version: "21.4.0", kind: "aar", resources: "com.google.android.gms.auth.api", for_: SignIn, sha256: "4938f0163fa4d652367afacdf5989632e515944fc3354e0cfc4a1d407893d2a1" },
    Library { group: "com.google.android.gms", name: "play-services-auth-api-phone", version: "18.0.2", kind: "aar", resources: "", for_: SignIn, sha256: "bfdf380e7400a9d950cba4dedc152b1bce614a87353009e851087428927cc240" },
    Library { group: "com.google.android.gms", name: "play-services-auth-base", version: "18.0.10", kind: "aar", resources: "", for_: SignIn, sha256: "d8bff2c98d239633fb550229e527779425bfb51ff04b96ac0f12d3acba0b1f42" },
    Library { group: "com.google.android.gms", name: "play-services-base", version: "18.5.0", kind: "aar", resources: "com.google.android.gms.base", for_: Both, sha256: "59a5c0c2da12311d75d965ce1f419498536b1a167fb28ff7dfc2dfd9cefa4157" },
    Library { group: "com.google.android.gms", name: "play-services-basement", version: "18.9.0", kind: "aar", resources: "com.google.android.gms.common", for_: Both, sha256: "c6ed7236b1b3ce0296b508a5c0a09108fd52d83559d35cad2639505cd04ab255" },
    Library { group: "com.google.android.gms", name: "play-services-fido", version: "20.0.1", kind: "aar", resources: "", for_: SignIn, sha256: "b3526f0caedaa96c526cc4c9ba94b229dad5afe31f32f46f6cd668a03624fd42" },
    Library { group: "com.google.android.gms", name: "play-services-location", version: "19.0.0", kind: "aar", resources: "", for_: Billing, sha256: "6b205c43ba5df751eca8ce9dae7a58effafac7d637fb4fc708a7522d1b99cf80" },
    Library { group: "com.google.android.gms", name: "play-services-places-placereport", version: "17.0.0", kind: "aar", resources: "", for_: Billing, sha256: "2c7fd63ad02f28150ae4ffe4615dac7d694d790e2c4667f777aedc8ee054e929" },
    Library { group: "com.google.android.gms", name: "play-services-tasks", version: "18.2.0", kind: "aar", resources: "", for_: Both, sha256: "7f2aaa8f502068eaf54356ca92aec04271d6e7c416c52c45c0d23440fcbd1654" },
    Library { group: "com.google.firebase", name: "firebase-encoders", version: "17.0.0", kind: "jar", resources: "", for_: Billing, sha256: "282a5a703f9b7eb56508dde97ea918e95d73318b157050f457f7a86dca750150" },
    Library { group: "com.google.firebase", name: "firebase-encoders-json", version: "18.0.0", kind: "aar", resources: "", for_: Billing, sha256: "80aece7e1ef58957ca2fc1957bc9208ec92a3a9528201331d3c63e3182570f97" },
    Library { group: "com.google.firebase", name: "firebase-encoders-proto", version: "16.0.0", kind: "jar", resources: "", for_: Billing, sha256: "293db96a0d1d43f033167881b638d8fde844e4e5495f5101cf52295765295e0e" },
    Library { group: "com.google.guava", name: "listenablefuture", version: "1.0", kind: "jar", resources: "", for_: Both, sha256: "e4ad7607e5c0477c6f890ef26a49cb8d1bb4dffb650bab4502afee64644e3069" },
    Library { group: "javax.inject", name: "javax.inject", version: "1", kind: "jar", resources: "", for_: Billing, sha256: "91c77044a50c481636c32d916fd89c9118a72195390452c81065080f957de7ff" },
    Library { group: "org.jetbrains", name: "annotations", version: "13.0", kind: "jar", resources: "", for_: Both, sha256: "ace2a10dc8e2d5fd34925ecac03e4988b2c0f851650c94b8cef49ba1bd111478" },
    Library { group: "org.jetbrains.kotlin", name: "kotlin-stdlib", version: "1.6.21", kind: "jar", resources: "", for_: Both, sha256: "739c526672bb337573b28f63afa8306eb088b0c3a0967f56d6c89f4a3012a492" },
    Library { group: "org.jetbrains.kotlin", name: "kotlin-stdlib-common", version: "1.6.21", kind: "jar", resources: "", for_: Both, sha256: "183bec59cd9f3a14957b190e8c879cf1194bd1f106b0a7b6e1cbb8790d242363" },
    Library { group: "org.jetbrains.kotlin", name: "kotlin-stdlib-jdk7", version: "1.6.0", kind: "jar", resources: "", for_: Both, sha256: "870d35fd266b2daf64c1080fe51824d3c368f7995384a8d7c5fc2fdc40eb7b3a" },
    Library { group: "org.jetbrains.kotlin", name: "kotlin-stdlib-jdk8", version: "1.6.0", kind: "jar", resources: "", for_: Both, sha256: "ab0547c495953214a5f2b28150014f4e02133678d52b77d76375ea235e443dbd" },
    Library { group: "org.jetbrains.kotlinx", name: "kotlinx-coroutines-android", version: "1.6.1", kind: "jar", resources: "", for_: Both, sha256: "961ebde8138779a299430ca325a86e28c490527a87ba518362fa45c44c7e7e95" },
    Library { group: "org.jetbrains.kotlinx", name: "kotlinx-coroutines-core-jvm", version: "1.6.1", kind: "jar", resources: "", for_: Both, sha256: "3a93ffd052844643c0fef950ae5578db47cccbe9e7176d681333182e232bb0f1" },
];

/// What the billing library's manifests ask for, outside `<application>`.
const HEAD: &str = r#"    <uses-permission android:name="com.android.vending.BILLING" />
    <uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />
    <queries>
        <intent>
            <action android:name="com.android.vending.billing.InAppBillingService.BIND" />
        </intent>
        <intent>
            <action android:name="com.google.android.apps.play.billingtestcompanion.BillingOverrideService.BIND" />
        </intent>
    </queries>
"#;

/// What the billing library's manifests put in `<application>`.
const BILLING_APPLICATION: &str = r#"        <meta-data android:name="com.google.android.play.billingclient.version" android:value="@BILLING@" />
        <activity
            android:name="com.android.billingclient.api.ProxyBillingActivity"
            android:configChanges="keyboard|keyboardHidden|screenLayout|screenSize|orientation"
            android:exported="false"
            android:theme="@android:style/Theme.Translucent.NoTitleBar" />
        <activity
            android:name="com.android.billingclient.api.ProxyBillingActivityV2"
            android:configChanges="keyboard|keyboardHidden|screenLayout|screenSize|orientation"
            android:exported="false"
            android:theme="@android:style/Theme.Translucent.NoTitleBar" />
        <service
            android:name="com.google.android.datatransport.runtime.backends.TransportBackendDiscovery"
            android:exported="false">
            <meta-data
                android:name="backend:com.google.android.datatransport.cct.CctBackendFactory"
                android:value="cct" />
        </service>
        <service
            android:name="com.google.android.datatransport.runtime.scheduling.jobscheduling.JobInfoSchedulerService"
            android:exported="false"
            android:permission="android.permission.BIND_JOB_SERVICE" />
        <receiver
            android:name="com.google.android.datatransport.runtime.scheduling.jobscheduling.AlarmManagerSchedulerBroadcastReceiver"
            android:exported="false" />
"#;

/// What both put there.
const APPLICATION: &str = r#"        <meta-data android:name="com.google.android.gms.version" android:value="@integer/google_play_services_version" />
        <activity
            android:name="com.google.android.gms.common.api.GoogleApiActivity"
            android:exported="false"
            android:theme="@android:style/Theme.Translucent.NoTitleBar" />
"#;

/// The sign-in's own activity. (The library's others serve a way of signing in this doesn't use.)
const SIGN_IN_APPLICATION: &str = r#"        <activity
            android:name="dev.velay.VelaySignIn"
            android:configChanges="density|keyboard|keyboardHidden|navigation|orientation|screenLayout|screenSize|uiMode"
            android:exported="false"
            android:theme="@android:style/Theme.Translucent.NoTitleBar" />
"#;

/// The first Android whose own Credential Manager signs in with Google, without a library.
const CREDENTIAL_MANAGER: u32 = 34;

/// Whether this build brings Play services' sign-in, for the phones it runs on that are older than
/// the system's own.
pub(super) fn signs_in_old_phones(ctx: &Ctx) -> bool {
    super::android::google_sign_in(ctx) && ctx.cfg.min_os.android_api < CREDENTIAL_MANAGER
}

impl For {
    fn wanted(self, ctx: &Ctx) -> bool {
        let (billing, sign_in) = (sells(ctx), signs_in_old_phones(ctx));
        match self {
            Billing => billing,
            SignIn => sign_in,
            Both => billing || sign_in,
        }
    }
}

/// Whether this build sells through Google Play: a phone's, never a headset's.
pub(super) fn sells(ctx: &Ctx) -> bool {
    ctx.target == Target::Android && ctx.cfg.play_billing
}

/// The libraries' part of the manifest, outside `<application>` and inside it.
pub(super) fn manifest_parts(ctx: &Ctx) -> (String, String) {
    let (mut head, mut application) = (String::new(), String::new());
    if Both.wanted(ctx) {
        application.push_str(APPLICATION);
    }
    if Billing.wanted(ctx) {
        head.push_str(HEAD);
        application.push_str(&BILLING_APPLICATION.replace("@BILLING@", BILLING_VERSION));
    }
    if SignIn.wanted(ctx) {
        application.push_str(SIGN_IN_APPLICATION);
    }
    (head, application)
}

/// Files an Android build takes in beside its own.
#[derive(Default)]
pub(super) struct Libraries {
    /// Their classes.
    pub jars: Vec<PathBuf>,
    /// Their resources, compiled.
    pub resources: Vec<PathBuf>,
    /// The packages whose `R` classes their code reads.
    pub packages: Vec<&'static str>,
}

/// The libraries this build needs: none, for one that neither sells nor signs in through Google.
pub(super) fn libraries(ctx: &Ctx, tools: &Path) -> Result<Libraries> {
    let mut out = Libraries::default();
    let wanted: Vec<&Library> = LIBRARIES.iter().filter(|l| l.for_.wanted(ctx)).collect();
    if wanted.is_empty() {
        return Ok(out);
    }
    let cache = ctx.engine.join("target/velay-export/cache/google");
    fetch(&cache, &wanted)?;
    let work = ctx.work.join("libraries");
    util::remove(&work)?;
    for lib in wanted {
        let file = cache.join(lib.file());
        if lib.kind == "jar" {
            out.jars.push(file);
            continue;
        }
        let dir = work.join(lib.name);
        std::fs::create_dir_all(&dir)?;
        util::run(Command::new("unzip").arg("-qo").arg(&file).arg("-d").arg(&dir), mins(1))?;
        // Named for the library: a compiler's message then says whose class it is.
        let jar = work.join(format!("{}.jar", lib.name));
        std::fs::rename(dir.join("classes.jar"), &jar).with_context(|| format!("{} has no classes", lib.file()))?;
        // One that only names others has an archive with nothing in it, which d8 won't read.
        if util::output(Command::new("unzip").arg("-l").arg(&jar), mins(1)).is_ok_and(|l| l.contains(".class")) {
            out.jars.push(jar);
        }
        if dir.join("res").is_dir() {
            let flat = work.join(format!("{}.zip", lib.name));
            util::run(
                Command::new(tools.join("aapt2")).arg("compile").arg("--dir").arg(dir.join("res")).arg("-o").arg(&flat),
                mins(1),
            )?;
            out.resources.push(flat);
        }
        if !lib.resources.is_empty() {
            out.packages.push(lib.resources);
        }
    }
    Ok(out)
}

impl Library {
    fn file(&self) -> String {
        format!("{}-{}.{}", self.name, self.version, self.kind)
    }

    fn url(&self) -> String {
        let elsewhere = ["javax.", "org.jetbrains", "com.google.guava"];
        let home = if elsewhere.iter().any(|g| self.group.starts_with(g)) {
            "https://repo1.maven.org/maven2"
        } else {
            "https://dl.google.com/dl/android/maven2"
        };
        format!("{home}/{}/{}/{}/{}", self.group.replace('.', "/"), self.name, self.version, self.file())
    }
}

/// Downloads those of `wanted` that `cache` lacks, and checks every one against its pinned hash.
fn fetch(cache: &Path, wanted: &[&Library]) -> Result<()> {
    std::fs::create_dir_all(cache)?;
    let missing: Vec<&Library> = wanted.iter().copied().filter(|l| !cache.join(l.file()).exists()).collect();
    if !missing.is_empty() {
        let mut curl = Command::new("curl");
        curl.args(["-fsSL", "--parallel", "--parallel-max", "8", "--retry", "6", "--max-time", "240"]);
        for lib in &missing {
            curl.arg("-o").arg(cache.join(lib.file())).arg(lib.url());
        }
        util::run(&mut curl, mins(5)).with_context(|| {
            format!(
                "couldn't download Google's libraries for sign-in and purchases; to build offline, put its files in {}",
                cache.display()
            )
        })?;
    }
    for lib in wanted {
        check(&cache.join(lib.file()), lib.sha256)?;
    }
    Ok(())
}

/// Removes `file` and fails unless its content is the pinned one.
fn check(file: &Path, pinned: &str) -> Result<()> {
    let got = sha256(file)?;
    if got != pinned {
        util::remove(file)?;
        anyhow::bail!("{} doesn't match its pinned hash (got {got}); it was removed, and not used", file.display());
    }
    Ok(())
}

/// Google's own tool for app bundles.
const BUNDLETOOL: &str = "1.18.3";
const BUNDLETOOL_SHA256: &str = "a099cfa1543f55593bc2ed16a70a7c67fe54b1747bb7301f37fdfd6d91028e29";

/// Libraries stay uncompressed and load in place, on phones with 16 KB memory pages too.
const BUNDLE_CONFIG: &str =
    r#"{"optimizations": {"uncompressNativeLibraries": {"enabled": true, "alignment": "PAGE_ALIGNMENT_16K"}}}"#;

/// `$VELAY_BUNDLETOOL`, or the pinned release, downloaded once.
fn bundletool(ctx: &Ctx) -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("VELAY_BUNDLETOOL") {
        return Ok(p.into());
    }
    let jar = ctx.engine.join("target/velay-export/cache").join(format!("bundletool-{BUNDLETOOL}.jar"));
    if !jar.exists() {
        std::fs::create_dir_all(jar.parent().unwrap())?;
        let url = format!(
            "https://github.com/google/bundletool/releases/download/{BUNDLETOOL}/bundletool-all-{BUNDLETOOL}.jar"
        );
        util::run(Command::new("curl").args(["-fsSL", "--max-time", "240", "-o"]).arg(&jar).arg(&url), mins(5))
            .context("couldn't download bundletool; to build offline, set VELAY_BUNDLETOOL to its jar")?;
    }
    check(&jar, BUNDLETOOL_SHA256)?;
    Ok(jar)
}

/// Makes the `.aab` Play takes, unsigned, from the linked APK (its manifest, resources and assets,
/// before anything else went in), the dex files in `dex` and the libraries in `stage/lib`.
pub(super) fn bundle(ctx: &Ctx, tools: &Path, linked: &Path, dex: &Path, stage: &Path, work: &Path) -> Result<PathBuf> {
    let tool = bundletool(ctx)?;
    let proto = work.join("proto.apk");
    util::run(
        Command::new(tools.join("aapt2")).args(["convert", "--output-format", "proto", "-o"]).arg(&proto).arg(linked),
        mins(5),
    )?;
    let base = work.join("base");
    std::fs::create_dir_all(&base)?;
    util::run(Command::new("unzip").arg("-qo").arg(&proto).arg("-d").arg(&base), mins(5))?;
    std::fs::create_dir_all(base.join("manifest"))?;
    std::fs::rename(base.join("AndroidManifest.xml"), base.join("manifest/AndroidManifest.xml"))?;
    util::copy_tree(&stage.join("lib"), &base.join("lib"), &|_| false)?;
    if dex.is_dir() {
        util::copy_tree(dex, &base.join("dex"), &|_| false)?;
    }
    let module = work.join("base.zip");
    util::run(Command::new("zip").args(["-q", "-r", "-0"]).arg(&module).arg(".").current_dir(&base), mins(5))?;
    let config = work.join("BundleConfig.json");
    util::write(&config, BUNDLE_CONFIG)?;
    let aab = work.join("unsigned.aab");
    util::run(
        Command::new("java")
            .arg("-jar")
            .arg(&tool)
            .arg("build-bundle")
            .arg(format!("--modules={}", module.display()))
            .arg(format!("--config={}", config.display()))
            .arg(format!("--output={}", aab.display())),
        mins(5),
    )
    .context("the app bundle for Google Play needs a JDK (java)")?;
    Ok(aab)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_library_is_pinned_once() {
        let mut names: Vec<_> = LIBRARIES.iter().map(|l| (l.group, l.name)).collect();
        names.dedup();
        assert_eq!(names.len(), LIBRARIES.len(), "sorted by name, each there once");
        assert!(LIBRARIES.iter().all(|l| l.sha256.len() == 64 && matches!(l.kind, "jar" | "aar")));
        let billing = LIBRARIES.iter().find(|l| l.name == "billing").unwrap();
        assert_eq!(billing.version, BILLING_VERSION);
        assert_eq!(
            billing.url(),
            format!(
                "https://dl.google.com/dl/android/maven2/com/android/billingclient/billing/{v}/billing-{v}.aar",
                v = BILLING_VERSION
            )
        );
    }

    #[test]
    fn a_file_that_isnt_the_pinned_one_is_removed() {
        let f = std::env::temp_dir().join(format!("velay_pin_{}", std::process::id()));
        std::fs::write(&f, b"abc").unwrap();
        check(&f, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad").unwrap();
        assert!(check(&f, &"0".repeat(64)).unwrap_err().to_string().contains("pinned hash"));
        assert!(!f.exists());
    }
}
