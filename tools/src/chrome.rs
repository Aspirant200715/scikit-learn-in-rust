//! A small synchronous Chrome DevTools client for the Three.js playbook.
//! The temporary profile and loopback socket belong to a single command.
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use tungstenite::{Message, WebSocket};

const TIMEOUT: Duration = Duration::from_secs(25);

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub struct Browser {
    socket: WebSocket<TcpStream>,
    _process: Process,
    profile: tempfile::TempDir,
    session: Option<Value>,
    seq: u64,
    download: Option<String>,
    committed: Option<String>,
}

fn executable() -> PathBuf {
    env::var_os("CHROME_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if cfg!(target_os = "macos") {
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome".into()
            } else if cfg!(windows) {
                r"C:\Program Files\Google\Chrome\Application\chrome.exe".into()
            } else if !std::path::Path::new("/usr/bin/google-chrome").is_file()
                && std::path::Path::new("/usr/bin/chromium").is_file()
            {
                "/usr/bin/chromium".into()
            } else {
                "google-chrome".into()
            }
        })
}

impl Browser {
    pub fn launch() -> Result<Self> {
        let profile = tempfile::Builder::new()
            .prefix("chrome-")
            .tempdir_in(fs::canonicalize("target")?)?;
        let mut chrome = Command::new(executable());
        // Hosted Linux runners have no hardware GPU.
        if cfg!(target_os = "linux") && env::var_os("CI").is_some() {
            chrome.args(["--use-gl=angle", "--use-angle=swiftshader"]);
        }
        let mut process = Process(
            chrome
                .args([
                    "--headless",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-renderer-backgrounding",
                    "--disable-backgrounding-occluded-windows",
                    "--remote-debugging-port=0",
                    "--remote-debugging-address=127.0.0.1",
                ])
                .arg(format!("--user-data-dir={}", profile.path().display()))
                .arg("about:blank")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .context("install Chrome or set CHROME_PATH to its executable")?,
        );
        let stderr = process.0.stderr.take().unwrap();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if let Some(url) = line.strip_prefix("DevTools listening on ") {
                    let _ = tx.send(url.to_string());
                }
            }
        });
        let url = rx
            .recv_timeout(TIMEOUT)
            .context("Chrome did not open a DevTools socket")?;
        let addr: SocketAddr = url
            .strip_prefix("ws://")
            .and_then(|s| s.split('/').next())
            .context("unexpected DevTools address")?
            .parse()?;
        ensure!(addr.ip().is_loopback(), "expected local Chrome");
        let tcp = TcpStream::connect_timeout(&addr, TIMEOUT)?;
        tcp.set_read_timeout(Some(TIMEOUT))?;
        tcp.set_write_timeout(Some(TIMEOUT))?;
        let (socket, _) = tungstenite::client(url.as_str(), tcp)?;
        let mut browser = Self {
            socket,
            _process: process,
            profile,
            session: None,
            seq: 0,
            download: None,
            committed: None,
        };
        browser.call(
            "Browser.setDownloadBehavior",
            json!({"behavior":"allowAndName",
            "downloadPath":browser.profile.path(),"eventsEnabled":true}),
        )?;
        let target = browser.call("Target.createTarget", json!({"url":"about:blank"}))?;
        let session = browser.call(
            "Target.attachToTarget",
            json!({"targetId":target["targetId"],"flatten":true}),
        )?;
        browser.session = Some(session["sessionId"].clone());
        browser.call("Page.bringToFront", json!({}))?;
        browser.call("Page.enable", json!({}))?;
        browser.call("Runtime.enable", json!({}))?;
        browser.call(
            "Emulation.setEmulatedMedia",
            json!({"features":[{"name":"prefers-reduced-motion","value":"reduce"}]}),
        )?;
        Ok(browser)
    }

    fn receive(&mut self, deadline: Instant) -> Result<Value> {
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            ensure!(!remaining.is_zero(), "Chrome command timed out");
            self.socket.get_ref().set_read_timeout(Some(remaining))?;
            let Message::Text(body) = self.socket.read()? else {
                continue;
            };
            let v: Value = serde_json::from_str(&body)?;
            match v["method"].as_str() {
                Some("Runtime.exceptionThrown") => {
                    bail!("browser exception: {}", v["params"]["exceptionDetails"])
                }
                // Frame commit can precede the Page.navigate response. Only the
                // top-level document is relevant; subresources may still be loading.
                Some("Page.frameNavigated") if v["params"]["frame"]["parentId"].is_null() => {
                    self.committed = v["params"]["frame"]["loaderId"].as_str().map(str::to_owned);
                }
                Some("Browser.downloadProgress") if v["params"]["state"] == "completed" => {
                    self.download = v["params"]["guid"].as_str().map(str::to_owned);
                }
                Some("Browser.downloadProgress") if v["params"]["state"] == "canceled" => {
                    bail!("Chrome canceled the download")
                }
                _ => {}
            }
            return Ok(v);
        }
    }

    pub fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        self.call_with_timeout(method, params, TIMEOUT)
    }

    fn call_with_timeout(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value> {
        self.seq += 1;
        let mut msg = json!({"id":self.seq,"method":method,"params":params});
        if let Some(session) = &self.session {
            msg["sessionId"] = session.clone();
        }
        self.socket.send(Message::text(msg.to_string()))?;
        let deadline = Instant::now() + timeout;
        loop {
            let mut v = self
                .receive(deadline)
                .with_context(|| format!("waiting for {method}"))?;
            if v["id"] == self.seq {
                ensure!(v["error"].is_null(), "{method}: {}", v["error"]);
                return Ok(v["result"].take());
            }
        }
    }

    pub fn resize(&mut self, width: u32, height: u32, scale: f64) -> Result<()> {
        self.call(
            "Emulation.setDeviceMetricsOverride",
            json!({"width":width,"height":height,
            "deviceScaleFactor":scale,"mobile":false}),
        )?;
        Ok(())
    }

    pub fn open(&mut self, url: &str) -> Result<()> {
        let status = self.call("Page.navigate", json!({"url":url}))?;
        ensure!(
            status["errorText"].is_null(),
            "failed to load {url}: {status}"
        );
        // Fragment-only navigations reuse the document and have no loader.
        if let Some(loader) = status["loaderId"].as_str() {
            let deadline = Instant::now() + TIMEOUT;
            while self.committed.as_deref() != Some(loader) {
                self.receive(deadline)
                    .with_context(|| format!("committing navigation to {url}"))?;
            }
        }
        // Read the actual document state instead of depending on delivery of
        // a one-shot lifecycle notification. Allow for cold software WebGL on CI.
        self.evaluate(
            "if (document.readyState !== 'complete') {
                await new Promise(resolve=>window.addEventListener('load',resolve,{once:true}));
             }
             await document.fonts.ready; await frame()",
            Duration::from_secs(75),
        )
        .with_context(|| format!("loading {url}"))?;
        Ok(())
    }

    pub fn eval(&mut self, body: &str) -> Result<Value> {
        self.evaluate(body, TIMEOUT)
    }

    fn evaluate(&mut self, body: &str, timeout: Duration) -> Result<Value> {
        let expr = format!(
            "(async()=>{{const el=id=>document.getElementById(id),frame=()=>new Promise(requestAnimationFrame);{body}}})()"
        );
        let mut v = self.call_with_timeout(
            "Runtime.evaluate",
            json!({"expression":expr,"awaitPromise":true,
            "returnByValue":true,"userGesture":true,"timeout":timeout.as_millis()-1000}),
            timeout,
        )?;
        ensure!(
            v["exceptionDetails"].is_null(),
            "page evaluation failed: {}",
            v["exceptionDetails"]
        );
        Ok(v["result"]["value"].take())
    }

    pub fn screenshot(&mut self) -> Result<Vec<u8>> {
        let result = self.call("Page.captureScreenshot", json!({"format":"png"}))?;
        Ok(BASE64_STANDARD.decode(result["data"].as_str().context("missing screenshot")?)?)
    }

    pub fn download(&mut self, click: &str) -> Result<Vec<u8>> {
        self.download = None;
        self.eval(click)?;
        let deadline = Instant::now() + TIMEOUT;
        while self.download.is_none() {
            self.receive(deadline).context("waiting for the download")?;
        }
        let id = self.download.take().unwrap();
        ensure!(
            id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'),
            "unexpected download ID"
        );
        Ok(fs::read(self.profile.path().join(id))?)
    }

    pub fn download_png(&mut self) -> Result<Vec<u8>> {
        let bytes = self.download("el('saveFigure').click()")?;
        ensure!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n") && bytes.len() > 50000,
            "expected rendered PNG"
        );
        Ok(bytes)
    }
}
