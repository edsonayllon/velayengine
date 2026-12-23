//! The person's own agent, run by the studio (plan: "Connecting the agent"). By default it's
//! the person's own Claude Code: the unmodified `claude` they installed and signed in to, run in
//! the project folder with Velay's MCP tools. The studio never touches their credentials.
//!
//! It runs as `claude -p` with stream-json in and out: the person's words go in as user
//! messages, and its event stream drives the sphere (thinking, calling tools, done) and the
//! history. Anything it writes goes to the history silently; it addresses the person only
//! through `ui_say` and `ui_ask` (see [`RULES`]).

use anyhow::{Context, Result};
use serde_json::{Value, json};

use super::picture::{self, Picture};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};

/// The project instructions every studio agent gets: when it may speak.
pub const RULES: &str = "You are the helper inside Velay's studio. The person sees only their game, full screen, and a sphere \
that shows your state. They can't see anything you write. Do the work through the velay MCP tools and show it in the game. \
Speak only through velay ui_say (one short spoken line) and ui_ask (a question; for taste, build two or three variants on \
branches and pass them as variants so the person picks by looking). Use them ONLY for: (1) a question only the person can \
answer; (2) something costly or hard to undo (spending credits, publishing, deleting); (3) a finished request that's ready to \
look at; (4) a problem you can't get past. For long jobs, set a progress note with ui_status: one short plain sentence in \
the first person about what you're doing now (\"Making the cards swing as they move\"), never a bare label, because the person may \
hear it read aloud. Set a new one when you move on to the next part, not for every tool call. For behaviour a still \
frame can't show, use ui_demo. The person may attach pictures: a reference to work from, or a screenshot of what's wrong. When the person points at something, the message tells you which entity. Keep turns short. \
Begin your last message of a turn with one plain sentence of at most ten words saying what changed in the game (\"The tower is twice as \
tall.\"): it names the step in the person's history. \
Game rules and logic are Rust code in this world's game/ folder: create and edit those files with your file tools (you may write \
anywhere inside this world's folder, and nowhere else), then build with code_build and load with code_reload. Until code_reload succeeds the person still sees the old game: \
when it isn't playing, their window shows the game's first frame under the loaded code (view_capture {session:'preview'} is exactly \
what they see). There is no shell. You may read the web (WebSearch, WebFetch) for \
references such as a game's rules. Nobody can grant a permission while you work: if a tool is refused, don't wait for it; \
carry on without it, or say what's missing with ui_say.";

/// Finds the person's `claude`, looking where installers put it as well as on `PATH`.
///
/// An app opened from the Dock gets a short `PATH` without the shell's additions (nvm, `~/.local/bin`),
/// so `PATH` alone misses an agent that works fine in a terminal. This is called every time an
/// agent starts and never cached, so one installed while the studio is open is found on the next
/// request, with no restart.
pub fn find_claude() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let path = std::env::var_os("PATH").unwrap_or_default();
    let nvm: Vec<PathBuf> = home
        .iter()
        .filter_map(|h| std::fs::read_dir(h.join(".nvm/versions/node")).ok())
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path().join("bin")))
        .collect();
    find_claude_in(home.as_deref(), std::env::split_paths(&path).collect(), nvm, &|p| p.is_file())
}

/// [`find_claude`] over given folders: `PATH` first, then the usual install locations.
pub fn find_claude_in(
    home: Option<&Path>,
    path: Vec<PathBuf>,
    mut nvm_bins: Vec<PathBuf>,
    is_file: &dyn Fn(&Path) -> bool,
) -> Option<PathBuf> {
    nvm_bins.sort();
    nvm_bins.reverse(); // the newest Node first
    let usual = home
        .into_iter()
        .flat_map(|h| [h.join(".local/bin"), h.join(".claude/local"), h.join(".npm-global/bin")])
        .chain(["/opt/homebrew/bin", "/usr/local/bin"].map(PathBuf::from));
    path.into_iter().chain(usual).chain(nvm_bins).map(|dir| dir.join("claude")).find(|p| is_file(p))
}

/// Which Claude does the work. The person picks it on the studio's Model sheet; both agent
/// paths run it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Model {
    Fable,
    Opus,
    Sonnet,
    Haiku,
}

impl Model {
    /// Every model, most capable first (the order the sheet shows them in).
    pub const ALL: [Model; 4] = [Model::Fable, Model::Opus, Model::Sonnet, Model::Haiku];

    /// The exact model id, the same on both paths.
    pub fn id(self) -> &'static str {
        match self {
            Model::Fable => "claude-fable-5-1",
            Model::Opus => "claude-opus-5-5",
            Model::Sonnet => "claude-sonnet-5-5",
            Model::Haiku => "claude-haiku-5-5",
        }
    }

    /// Its name, as people who use Claude call it.
    pub fn label(self) -> &'static str {
        match self {
            Model::Fable => "Fable",
            Model::Opus => "Opus",
            Model::Sonnet => "Sonnet",
            Model::Haiku => "Haiku",
        }
    }

    pub fn from_id(id: &str) -> Option<Model> {
        Model::ALL.into_iter().find(|m| m.id() == id)
    }

    /// Whether the Messages API takes server-side refusal fallbacks (`fallbacks: "default"`) for it.
    /// Haiku has none, and sending the field there is refused.
    pub fn has_fallbacks(self) -> bool {
        self != Model::Haiku
    }
}

/// How hard the model thinks before it acts (`--effort` / `output_config.effort`). Every model
/// in [`Model::ALL`] takes all five.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    /// Every level, least first.
    pub const ALL: [Effort; 5] = [Effort::Low, Effort::Medium, Effort::High, Effort::XHigh, Effort::Max];

    /// The level as Claude Code's `--effort` and the API's `output_config.effort` spell it.
    pub fn api(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
            Effort::Max => "max",
        }
    }

    /// The level in words.
    pub fn label(self) -> &'static str {
        match self {
            Effort::Low => "Low",
            Effort::Medium => "Medium",
            Effort::High => "High",
            Effort::XHigh => "Extra high",
            Effort::Max => "Max",
        }
    }

    pub fn from_api(s: &str) -> Option<Effort> {
        Effort::ALL.into_iter().find(|e| e.api() == s)
    }
}

/// The mind the agent works with: a model and an effort. Chosen once and kept for every world on
/// this computer (`~/.velay/studio.json`), because a preference set once stays set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mind {
    pub model: Model,
    pub effort: Effort,
}

impl Default for Mind {
    /// Opus at high effort: building a game is long agentic coding, which wants at least high,
    /// and Opus is the capable model that doesn't cost Fable's premium.
    fn default() -> Self {
        Mind { model: Model::Opus, effort: Effort::High }
    }
}

impl Mind {
    /// "Opus · High": what the bar's chip says.
    pub fn label(&self) -> String {
        format!("{} · {}", self.model.label(), self.effort.label())
    }

    /// Reads the mind from a preferences object; anything missing or unknown is the default.
    pub fn from_prefs(v: &Value) -> Mind {
        let d = Mind::default();
        Mind {
            model: v["model"].as_str().and_then(Model::from_id).unwrap_or(d.model),
            effort: v["effort"].as_str().and_then(Effort::from_api).unwrap_or(d.effort),
        }
    }

    /// Writes the mind into a preferences object, keeping its other keys.
    pub fn to_prefs(&self, v: &mut Value) {
        if !v.is_object() {
            *v = json!({});
        }
        v["model"] = json!(self.model.id());
        v["effort"] = json!(self.effort.api());
    }
}

/// What the agent is doing, as the studio needs it.
#[derive(Clone, Debug, PartialEq)]
pub enum Signal {
    /// The session started (`model` is the agent's model, for the history; `session` is Claude
    /// Code's session id, so a restart on another model carries on the same conversation).
    Started { model: Option<String>, session: Option<String> },
    /// It is thinking or writing.
    Thinking,
    /// It is calling a tool.
    Tool(String),
    /// Text it wrote (history only).
    Text(String),
    /// The turn finished: the result text and, on a paid path, what it cost.
    Done { text: String, cost_usd: Option<f64>, error: bool },
    /// The process ended or couldn't be read.
    Exited(String),
}

/// Turns one line of `claude --output-format stream-json` into signals.
pub fn parse_line(line: &str) -> Vec<Signal> {
    let Ok(v) = serde_json::from_str::<Value>(line) else { return Vec::new() };
    match v["type"].as_str() {
        Some("system") if v["subtype"] == "init" => {
            vec![Signal::Started {
                model: v["model"].as_str().map(String::from),
                session: v["session_id"].as_str().map(String::from),
            }]
        }
        Some("assistant") => {
            let mut out = Vec::new();
            for block in v["message"]["content"].as_array().into_iter().flatten() {
                match block["type"].as_str() {
                    Some("text") => {
                        let t = block["text"].as_str().unwrap_or("").trim();
                        if !t.is_empty() {
                            out.push(Signal::Text(t.to_string()));
                        }
                    }
                    Some("thinking") => out.push(Signal::Thinking),
                    Some("tool_use") => out.push(Signal::Tool(block["name"].as_str().unwrap_or("tool").to_string())),
                    _ => {}
                }
            }
            if out.is_empty() { vec![Signal::Thinking] } else { out }
        }
        Some("user") => vec![Signal::Thinking], // tool results coming back: it thinks next
        Some("result") => vec![Signal::Done {
            text: v["result"].as_str().unwrap_or("").to_string(),
            cost_usd: v["total_cost_usd"].as_f64(),
            error: v["is_error"].as_bool().unwrap_or(false),
        }],
        _ => Vec::new(),
    }
}

/// A user message in stream-json input format.
pub fn user_message(text: &str, pictures: &[Picture]) -> String {
    json!({"type": "user", "message": {"role": "user", "content": picture::content(text, pictures)}}).to_string()
}

/// A running agent.
pub struct Agent {
    child: Child,
    stdin: ChildStdin,
    pub signals: Receiver<Signal>,
}

impl Agent {
    /// Starts the person's `claude` in `project` with Velay's tools, on `mind`'s model and effort.
    /// `velay_exe` is the velay binary the MCP server runs from. `resume` carries on an earlier
    /// session (the same conversation, after the person changed the model). Errors name the fix
    /// ("install Claude Code ...").
    pub fn start(project: &Path, velay_exe: &Path, mind: Mind, resume: Option<&str>) -> Result<Agent> {
        let mcp = json!({"mcpServers": {"velay": {"command": velay_exe, "args": ["mcp"]}}}).to_string();
        // VELAY_AGENT_CMD swaps the command (tests use a stand-in that speaks stream-json).
        let command = match std::env::var_os("VELAY_AGENT_CMD") {
            Some(c) => PathBuf::from(c),
            None => find_claude().context(
                "Claude Code isn't installed: install it and sign in, or use Velay credits. \
                 It's looked for again on your next request, so there's no need to restart",
            )?,
        };
        let mut cmd = Command::new(command);
        // The person's choice on the Model sheet, over whatever their Claude Code defaults to.
        cmd.args(["--model", mind.model.id(), "--effort", mind.effort.api()]);
        if let Some(id) = resume {
            cmd.args(["--resume", id]);
        }
        let mut child = cmd
            .current_dir(project)
            // The agent runs as a child of the studio, so macOS holds the studio responsible
            // for everything it starts. Updating itself and setting up editor extensions aren't
            // part of a turn of building a game: the person's `claude` does those when they run
            // it themselves.
            .env("DISABLE_AUTOUPDATER", "1")
            .env("CLAUDE_CODE_IDE_SKIP_AUTO_INSTALL", "1")
            // The hub's hand-off is for the studio's own window, not one the agent opens.
            .env_remove(crate::window::HUB_FRAME)
            .env_remove(crate::window::HUB_READY)
            .env_remove(crate::window::HUB_SHOW)
            .args(["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"])
            // Making a game playable means writing its code. `acceptEdits` lets the agent create and
            // edit files inside this world's folder (its working directory) and nowhere else, so
            // the person isn't asked for what they opened the studio to do. Shell commands stay
            // off: builds go through Velay's own `code_build`.
            .args(["--permission-mode", "acceptEdits", "--disallowedTools", "Bash"])
            // Only Velay's tools. Without this the agent also starts every tool server the person
            // has set up for their own work (mail, documents, a video editor), which hands a game
            // helper access it has no use for. One of them (DaVinci Resolve's) writes inside its
            // app at startup, which macOS blocked as "Velay was prevented from modifying apps".
            .arg("--strict-mcp-config")
            // `-p` can't show a permission prompt, so a tool left off this list is refused, and the
            // agent stalled "waiting for web access". Reading the web only reads, so it's allowed:
            // building a known game starts from its rules.
            .args(["--mcp-config", &mcp, "--allowedTools", "mcp__velay,WebSearch,WebFetch"])
            .args(["--append-system-prompt", RULES])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("couldn't start your agent: install Claude Code (claude) and sign in with `claude auth login`")?;
        let stdin = child.stdin.take().context("agent stdin")?;
        let stdout = child.stdout.take().context("agent stdout")?;
        let (tx, rx): (Sender<Signal>, Receiver<Signal>) = channel();
        std::thread::Builder::new().name("velay-agent".into()).spawn(move || {
            for line in BufReader::new(stdout).lines() {
                match line {
                    Ok(l) => {
                        for s in parse_line(&l) {
                            if tx.send(s).is_err() {
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Signal::Exited(format!("{e}")));
                        return;
                    }
                }
            }
            let _ = tx.send(Signal::Exited("the agent stopped".into()));
        })?;
        Ok(Agent { child, stdin, signals: rx })
    }

    /// Sends the person's words, and the pictures that go with them.
    pub fn send(&mut self, text: &str, pictures: &[Picture]) -> Result<()> {
        writeln!(self.stdin, "{}", user_message(text, pictures)).context("the agent isn't running")?;
        self.stdin.flush()?;
        Ok(())
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Speaks a line aloud (macOS `say`), stopping whatever was being said. Returns the speaking
/// process so the person can talk over it.
pub fn speak(text: &str, previous: Option<Child>) -> Option<Child> {
    if let Some(mut p) = previous {
        let _ = p.kill();
    }
    if cfg!(target_os = "macos") {
        let mut say = Command::new("say");
        if let Some(voice) = system_voice() {
            say.args(["-v", voice]);
        }
        say.arg(text).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok()
    } else {
        None
    }
}

/// The voice the studio speaks with: `VELAY_VOICE` if set, else the most natural English voice
/// installed (the system's default is its oldest and most robotic). Looked up once.
fn system_voice() -> Option<&'static str> {
    static VOICE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    VOICE
        .get_or_init(|| {
            if let Ok(v) = std::env::var("VELAY_VOICE") {
                return (!v.trim().is_empty()).then(|| v.trim().to_string());
            }
            let list = Command::new("say").args(["-v", "?"]).stderr(Stdio::null()).output().ok()?;
            best_voice(&String::from_utf8_lossy(&list.stdout))
        })
        .as_deref()
}

/// Picks from `say -v ?` output: an English Premium voice, else an Enhanced one, else none (the
/// system default). Those two tiers are the neural voices a person downloads in System Settings.
pub fn best_voice(list: &str) -> Option<String> {
    let english = |tier: &str| {
        list.lines().find_map(|line| {
            // `Ava (Premium)      en_US    # Hello! ...`: the name runs up to the locale column.
            let (head, _) = line.split_once('#')?;
            let head = head.trim_end();
            let (name, locale) = head.rsplit_once(char::is_whitespace)?;
            (locale.starts_with("en") && name.contains(tier)).then(|| name.trim().to_string())
        })
    };
    english("(Premium)").or_else(|| english("(Enhanced)"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_json_drives_the_sphere() {
        let init = r#"{"type":"system","subtype":"init","model":"claude-opus-5-5","session_id":"s1","tools":[]}"#;
        assert_eq!(
            parse_line(init),
            vec![Signal::Started { model: Some("claude-opus-5-5".into()), session: Some("s1".into()) }]
        );
        let tool = r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Making it taller."},{"type":"tool_use","name":"mcp__velay__world_apply_ops","input":{}}]}}"#;
        assert_eq!(
            parse_line(tool),
            vec![Signal::Text("Making it taller.".into()), Signal::Tool("mcp__velay__world_apply_ops".into())]
        );
        let result = r#"{"type":"result","subtype":"success","is_error":false,"result":"The tower is twice as tall.","total_cost_usd":0.012}"#;
        assert_eq!(
            parse_line(result),
            vec![Signal::Done { text: "The tower is twice as tall.".into(), cost_usd: Some(0.012), error: false }]
        );
        assert!(parse_line("not json").is_empty());
    }

    #[test]
    fn the_mind_is_kept_beside_the_other_preferences() {
        // Nothing saved yet: Opus at high effort.
        assert_eq!(Mind::from_prefs(&json!({})), Mind { model: Model::Opus, effort: Effort::High });
        let mut p = json!({"voice": true});
        Mind { model: Model::Fable, effort: Effort::XHigh }.to_prefs(&mut p);
        assert_eq!(p, json!({"voice": true, "model": "claude-fable-5-1", "effort": "xhigh"}), "voice is kept");
        assert_eq!(Mind::from_prefs(&p), Mind { model: Model::Fable, effort: Effort::XHigh });
        // A model since retired, or a hand-edited file, falls back rather than failing.
        assert_eq!(Mind::from_prefs(&json!({"model": "claude-opus-4-1", "effort": "loud"})), Mind::default());
        assert_eq!(Mind { model: Model::Haiku, effort: Effort::XHigh }.label(), "Haiku · Extra high");
        assert!(!Model::Haiku.has_fallbacks() && Model::Fable.has_fallbacks());
    }

    #[test]
    fn the_most_natural_installed_voice_is_chosen() {
        let compact =
            "Albert              en_US    # Hello! My name is Albert.\nSamantha (English (US)) en_US    # Hello!\n";
        assert_eq!(best_voice(compact), None, "only compact voices: leave the system default");
        let with_enhanced =
            format!("{compact}Evan (Enhanced)     en_US    # Hello!\nAmelie (Premium)    fr_CA    # Bonjour!\n");
        assert_eq!(best_voice(&with_enhanced).as_deref(), Some("Evan (Enhanced)"), "not a French voice");
        let with_premium = format!("{with_enhanced}Ava (Premium)       en_US    # Hello!\n");
        assert_eq!(best_voice(&with_premium).as_deref(), Some("Ava (Premium)"));
    }

    #[test]
    fn claude_is_found_off_the_path() {
        let home = Path::new("/Users/p");
        let find = |path: &[&str], nvm: &[&str], present: &[&str]| {
            find_claude_in(
                Some(home),
                path.iter().map(PathBuf::from).collect(),
                nvm.iter().map(PathBuf::from).collect(),
                &|p| present.iter().any(|x| Path::new(x) == p),
            )
        };
        // A Dock-launched app: PATH is the system's, the agent is in ~/.local/bin.
        let dock = ["/usr/bin", "/bin"];
        assert_eq!(find(&dock, &[], &["/Users/p/.local/bin/claude"]), Some("/Users/p/.local/bin/claude".into()));
        // Under nvm, the newest Node's copy.
        let nvm = ["/Users/p/.nvm/versions/node/v22.1.0/bin", "/Users/p/.nvm/versions/node/v24.16.0/bin"];
        let both =
            ["/Users/p/.nvm/versions/node/v22.1.0/bin/claude", "/Users/p/.nvm/versions/node/v24.16.0/bin/claude"];
        assert_eq!(find(&dock, &nvm, &both), Some(both[1].into()));
        // PATH wins when it has one; nothing anywhere is None.
        assert_eq!(find(&["/custom"], &nvm, &["/custom/claude", both[1]]), Some("/custom/claude".into()));
        assert_eq!(find(&dock, &nvm, &[]), None);
        let m: Value = serde_json::from_str(&user_message("make it red", &[])).unwrap();
        assert_eq!(m["message"]["content"][0]["text"], "make it red");
    }
}
