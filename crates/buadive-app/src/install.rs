//! Per-user, pinned voice pack. Download to staging and verify before publishing.
use anyhow::{Context, Result, ensure};
use buadive_core::{SpeechModel, VoiceConfig, paths::{ONNX_LIB, TRANSCRIBE_LIB}};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

type PinnedFile = (&'static str, &'static str, u64, &'static str);
#[cfg(windows)]
const SPEECH: PinnedFile = ("speech.whl", "https://files.pythonhosted.org/packages/c1/f5/ec28c26e2b922bf108620beff7526b222820f6ed9608ab3216de38f7cb8f/transcribe_cpp_native-0.6.0-py3-none-win_amd64.whl", 18283895, "962831b15077339d2b2fbf3a70d8ade163e67941577f5ffbee3797e5a7d20d4f");
#[cfg(windows)]
const ONNX: PinnedFile = ("runtime.whl", "https://files.pythonhosted.org/packages/a9/3e/27039badc39a1b01628b6b40b1ff1bf4a886e6dfb2f311c483606b7c86f7/onnxruntime-1.32.0-cp312-cp312-win_amd64.whl", 16698767, "efe7456952c243a05a53d5b8732953625144642c2f3989094277f6217f0c0c40");
#[cfg(target_os = "macos")]
const SPEECH: PinnedFile = ("speech.whl", "https://files.pythonhosted.org/packages/83/61/045b4540cae41707f09c71b584cf2dfcca9662b874f48fe8ce8a082fba6d/transcribe_cpp_native-0.6.0-py3-none-macosx_11_0_arm64.whl", 2838179, "cd55e62b8f164acb44d2a097c1b45ae919d37d819f2b6d86150b08bef44595f8");
#[cfg(target_os = "macos")]
const ONNX: PinnedFile = ("runtime.whl", "https://files.pythonhosted.org/packages/6f/a4/480cd367bc135dd9951c89d461cc6af6be9302cd2ce91e231f6cb0e7ee1b/onnxruntime-1.32.0-cp312-cp312-macosx_14_0_arm64.whl", 22519308, "d52510bbbcc880c13b826f7d75cdf33ac5cf0bb864d960000fc29ce73f0cb83e");
#[cfg(all(target_os="linux",not(any(target_arch="x86_64",target_arch="aarch64"))))]
const RUNTIME: [PinnedFile; 0] = [];
#[cfg(any(
    not(target_os = "linux"),
    target_arch = "x86_64",
    target_arch = "aarch64"
))]
const RUNTIME: [PinnedFile; 3] = [
    SPEECH,
    ONNX,
    ("silero_vad.onnx", "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx", 2204103, "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
];

fn model_file(model: SpeechModel) -> PinnedFile {
    match model {
        SpeechModel::Cohere2Nano => (
            model.file_name(),
            "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/e964315c3683c5c767418452ccce0819f455ac11/cohere-transcribe-2.0-nano-Q4_K_M.gguf",
            334728224,
            "96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81",
        ),
        SpeechModel::Moonshine => (model.file_name(), "https://huggingface.co/handy-computer/moonshine-streaming-medium-gguf/resolve/56302cde2ae162d1357a833d91775bcd06e91e1b/moonshine-streaming-medium-Q8_0.gguf", 295793568, "f7c9564249b508f6012927ec4f9e536087da53a7047f858ca9975bea5f75299e"),
        SpeechModel::GigaAm => (model.file_name(), "https://huggingface.co/handy-computer/gigaam-v4-e2e-rnnt-gguf/resolve/442d9ac7b0e71f6db48ad8021600a51bf48509c8/gigaam-v4-e2e-rnnt-Q8_0.gguf", 255076352, "debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29"),
        SpeechModel::WhisperUrdu => (model.file_name(), "https://huggingface.co/handy-computer/whisper-small-gguf/resolve/4afdc7942ecf1997f359deae48a63506b062eac4/whisper-small-Q5_K_M.gguf", 193749056, "326cd00c3e7217c751667c7c1600eaf7e0de174e186ca2c16b4bf590251c3c3b"),
        SpeechModel::Qwen3Asr => (model.file_name(), "https://huggingface.co/handy-computer/Qwen3-ASR-0.6B-gguf/resolve/7e7c69a577fa2725dfedbe34b5e999336e30a19b/Qwen3-ASR-0.6B-Q4_K_M.gguf", 589560480, "5b58f32a58ffa2c8783e0b0963485623e286e6272d953dfc9e28bc3447dee0c0"),
        SpeechModel::GroqWhisperTurbo => (model.file_name(), "", 0, ""),
    }
}

/// Pinned immutable Hugging Face files for `Dive-Reflex-0.6B` (domain-imatrix GGUF Q4_K_M + GBNF, 378 MB).
const REFLEX_FILES: [PinnedFile; 2] = [
    (
        "dive-reflex-0.6b-Q4_K_M.gguf",
        "https://huggingface.co/alisharjeell/dive-reflex-0.6b-gguf/resolve/96c731cf7c293beb2a19d89d8ac44c5e2aeb7e77/dive-reflex-0.6b-Q4_K_M.gguf",
        396_710_688,
        "d9dd88d35ca1f8e4cfe5508b11ac233b6abfa2a21590388d606010ba2359e829",
    ),
    (
        "dive_ril.gbnf",
        "https://huggingface.co/alisharjeell/dive-reflex-0.6b-gguf/resolve/96c731cf7c293beb2a19d89d8ac44c5e2aeb7e77/dive_ril.gbnf",
        1_290,
        "0fb3b192c0987cfadc65eb20ac0b751868715851646701ab8f415a84070104b4",
    ),
];

/// Download size of the pinned `Dive-Reflex-0.6B` Q4_K_M CPU pack in MiB (~378 MiB).
pub fn reflex_download_mb() -> u64 {
    REFLEX_FILES.iter().map(|f| f.2).sum::<u64>() >> 20
}

/// Pinned immutable Hugging Face files for `OmniJev/OneJev-0.8B` (GGUF Q4_K_M + mmproj-Q8_0, 751 MB total).
const ONEJEV_FILES: [PinnedFile; 2] = [
    (
        buadive_providers::onejev::ONEJEV_MODEL_FILE,
        "https://huggingface.co/mradermacher/OneJev-0.8B-GGUF/resolve/428e979708430abab4317e86575cbafad0e9bec4/OneJev-0.8B.Q4_K_M.gguf",
        672_330_176,
        "7d944c726877d369bd131f9e8d74861cd2580a116799c128085a1f2e08d1509b",
    ),
    (
        buadive_providers::onejev::ONEJEV_MMPROJ_FILE,
        "https://huggingface.co/mradermacher/OneJev-0.8B-GGUF/resolve/428e979708430abab4317e86575cbafad0e9bec4/OneJev-0.8B.mmproj-Q8_0.gguf",
        115_923_712,
        "bef1d4970ec7ac0c4bb5cfb96e73472c61fbfa7915a1d7cfe9dd2a497f97a360",
    ),
];

/// Pinned immutable Hugging Face files for unified 4-mode `Dive-Vision-0.8B`
/// (domain-imatrix Q4_K_M + mmproj-Q8_0 + RIL GBNF, 620 MiB total — replaces both Reflex & OneJev).
const DIVE_VISION_FILES: [PinnedFile; 3] = [
    (
        buadive_providers::onejev::DIVE_VISION_MODEL_FILE,
        "https://huggingface.co/alisharjeell/dive-vision-0.8b-gguf/resolve/0356c51e59634c91aa792ef7d08908efd0d90226/dive-vision-0.8b-Q4_K_M.gguf",
        534_707_392,
        "611a2180fdbaa3159064e646dae84a4fd08340d4d6acc02d22dea663e78769f7",
    ),
    (
        buadive_providers::onejev::DIVE_VISION_MMPROJ_FILE,
        "https://huggingface.co/alisharjeell/dive-vision-0.8b-gguf/resolve/0356c51e59634c91aa792ef7d08908efd0d90226/dive-vision-0.8b.mmproj-Q8_0.gguf",
        115_923_136,
        "f1d6ceca3b686467071107762003623c2df972adce71f37953eb8f93126006f5",
    ),
    (
        "dive_vision_ril.gbnf",
        "https://huggingface.co/alisharjeell/dive-vision-0.8b-gguf/resolve/0356c51e59634c91aa792ef7d08908efd0d90226/dive_vision_ril.gbnf",
        1_336,
        "01a4677b990a95a840b891a2aaed4a3476f0e0f471175ed41f62880ef9cad5c3",
    ),
];

/// Download size of the pinned unified `Dive-Vision-0.8B` pack in MiB (~620 MiB).
pub fn vision_download_mb() -> u64 {
    DIVE_VISION_FILES.iter().map(|f| f.2).sum::<u64>() >> 20
}

/// Download size of the pinned `OneJev-0.8B` Vision + Text GGUF pack in MiB (~751 MiB).
pub fn onejev_download_mb() -> u64 {
    ONEJEV_FILES.iter().map(|f| f.2).sum::<u64>() >> 20
}

/// Total missing download size in MiB for Ultra-Fast local models.
/// Satisfied by either the unified `Dive-Vision-0.8B` pack (620 MiB) or both legacy packs.
pub fn ultra_fast_missing_mb() -> u64 {
    if buadive_providers::discover_dive_vision().is_installed() {
        return 0;
    }
    if buadive_providers::discover_local_reflex().model_path.is_some()
        && buadive_providers::discover_onejev().is_installed()
    {
        return 0;
    }
    vision_download_mb()
}

async fn download_pinned_set(
    dir: &Path,
    files: &[PinnedFile],
    mut progress: impl FnMut(u8),
) -> Result<()> {
    tokio::fs::create_dir_all(dir).await?;
    let client = reqwest::Client::builder()
        .https_only(true)
        .connect_timeout(std::time::Duration::from_secs(20))
        .read_timeout(std::time::Duration::from_secs(90))
        .build()?;

    let total: u64 = files.iter().map(|f| f.2).sum::<u64>().max(1);
    let mut received = 0u64;
    let mut percent = 0u8;

    for &(name, url, size, hash) in files {
        let dest = dir.join(name);
        if dest.is_file()
            && std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0) == size
        {
            received += size;
            let current = ((received * 100) / total).min(100) as u8;
            if current != percent {
                progress(current);
                percent = current;
            }
            continue;
        }
        let stage = dir.join(format!("{name}.part"));
        let mut response = client.get(url).send().await?.error_for_status()?;
        let mut file = tokio::fs::File::create(&stage).await?;
        let mut digest = Sha256::new();
        let mut count = 0u64;
        while let Some(bytes) = response.chunk().await? {
            count += bytes.len() as u64;
            ensure!(count <= size, "Unexpected size for {name}");
            digest.update(&bytes);
            file.write_all(&bytes).await?;
            let current = (((received + count) * 100) / total).min(100) as u8;
            if current != percent {
                progress(current);
                percent = current;
            }
        }
        file.flush().await?;
        drop(file);
        ensure!(
            count == size && format!("{:x}", digest.finalize()) == hash,
            "Could not verify SHA-256 for {name}. Retry the download."
        );
        tokio::fs::rename(stage, dest).await?;
        received += size;
    }
    progress(100);
    Ok(())
}

/// One-click SHA-256-verified installer for `Dive-Reflex-0.6B` (`Q4_K_M` + `dive_ril.gbnf`).
pub async fn download_reflex(progress: impl FnMut(u8)) -> Result<PathBuf> {
    let dir = buadive_providers::reflex_pack_dir()
        .context("Missing local application folder for reflex-pack")?;
    download_pinned_set(&dir, &REFLEX_FILES, progress).await?;
    Ok(dir)
}

/// One-click SHA-256-verified installer for `OmniJev/OneJev-0.8B` (GGUF Q4_K_M + vision mmproj)
/// into `%LOCALAPPDATA%\BUADive-Computer\onejev-pack\`. Skips files already on disk with matching size.
pub async fn download_onejev(progress: impl FnMut(u8)) -> Result<PathBuf> {
    let dir = buadive_providers::onejev_pack_dir()
        .context("Missing local application folder for onejev-pack")?;
    download_pinned_set(&dir, &ONEJEV_FILES, progress).await?;
    Ok(dir)
}

/// One-click SHA-256-verified installer for unified `Dive-Vision-0.8B` (GGUF Q4_K_M + mmproj + GBNF)
/// into `%LOCALAPPDATA%\BUADive-Computer\vision-pack\`.
pub async fn download_dive_vision(progress: impl FnMut(u8)) -> Result<PathBuf> {
    let dir = buadive_providers::vision_pack_dir()
        .context("Missing local application folder for vision-pack")?;
    download_pinned_set(&dir, &DIVE_VISION_FILES, progress).await?;
    Ok(dir)
}

/// Downloads the unified `Dive-Vision-0.8B` Ultra-Fast local pack (620 MiB) with SHA-256 verification.
pub async fn download_ultra_fast_packs(progress: impl FnMut(u8)) -> Result<()> {
    if ultra_fast_missing_mb() == 0 {
        return Ok(());
    }
    download_dive_vision(progress).await?;
    Ok(())
}

/// Download size in MiB, with or without the speech runtime.
pub fn download_mb(model: SpeechModel, runtime_ready: bool) -> u64 {
    if model.is_online() {
        return 0;
    }
    let runtime = if runtime_ready { 0 } else { RUNTIME.iter().map(|f| f.2).sum() };
    (model_file(model).2 + runtime) >> 20
}

#[cfg(windows)]
const REQUIRED: [&str; 4] = [TRANSCRIBE_LIB, ONNX_LIB, "ggml.dll", "ggml-cpu-x64.dll"];
#[cfg(target_os = "macos")]
const REQUIRED: [&str; 6] = [TRANSCRIBE_LIB, ONNX_LIB, "libggml.dylib", "libggml-base.dylib", "libggml-cpu.dylib", "libggml-metal.dylib"];

pub fn folder() -> Result<PathBuf> {
    Ok(buadive_core::paths::local_data_root().context("Missing local application folder")?
        .join("BUADive-Computer").join("voice-0.6"))
}

pub fn models_folder() -> Result<PathBuf> {
    Ok(buadive_core::paths::local_data_root().context("Missing local application folder")?
        .join("BUADive-Computer").join("models"))
}

pub fn configure(cfg: &mut VoiceConfig, dir: &Path, model: SpeechModel) {
    cfg.enabled = true;
    cfg.transcribe_dll_path = dir.join(TRANSCRIBE_LIB).to_string_lossy().into_owned();
    cfg.stt_model_path = dir.join(model.file_name()).to_string_lossy().into_owned();
    cfg.vad_model_path = dir.join("silero_vad.onnx").to_string_lossy().into_owned();
}

/// Fast one-click download of just the pinned speech model
/// when transcribe.cpp and Silero VAD are already available on this machine.
pub async fn download_model(model: SpeechModel, mut progress: impl FnMut(u8)) -> Result<PathBuf> {
    ensure!(!model.is_online(), "{} is an online ASR model and does not download files", model.display_name());
    let dir = models_folder()?;
    tokio::fs::create_dir_all(&dir).await?;
    let (name, url, size, hash) = model_file(model);
    let stage = dir.join(format!("{name}.part"));
    let dest = dir.join(name);

    let client = reqwest::Client::builder()
        .https_only(true)
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(45))
        .build()?;
    let mut response = client.get(url).send().await?.error_for_status()?;
    let mut file = tokio::fs::File::create(&stage).await?;
    let mut digest = Sha256::new();
    let mut count = 0u64;
    let mut percent = 0u8;
    while let Some(bytes) = response.chunk().await? {
        count += bytes.len() as u64;
        ensure!(count <= size, "Unexpected size for {name}");
        digest.update(&bytes);
        file.write_all(&bytes).await?;
        let current = ((count * 100) / size) as u8;
        if current != percent {
            progress(current);
            percent = current;
        }
    }
    file.flush().await?;
    drop(file);
    ensure!(
        count == size && format!("{:x}", digest.finalize()) == hash,
        "Could not verify {name}. Retry the download."
    );
    tokio::fs::rename(stage, &dest).await?;
    Ok(dest)
}

#[cfg(windows)]
fn library_name(name: &str) -> Option<&str> {
    (name == ONNX_LIB || name == TRANSCRIBE_LIB
        || (name.starts_with("ggml") && name.ends_with(".dll"))).then_some(name)
}

/// The ONNX Runtime wheel puts its version in the file name.
#[cfg(target_os = "macos")]
fn library_name(name: &str) -> Option<&str> {
    if name.starts_with("libonnxruntime.") && name.ends_with(".dylib") { return Some(ONNX_LIB); }
    (name == TRANSCRIBE_LIB || (name.starts_with("libggml") && name.ends_with(".dylib"))).then_some(name)
}

fn unpack(archive: &Path, root: &Path) -> Result<()> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(archive)?)?;
    for i in 0..zip.len() {
        let mut file = zip.by_index(i)?;
        let Some(path) = file.enclosed_name() else { continue };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        if let Some(name) = library_name(name) {
            std::io::copy(&mut file, &mut std::fs::File::create(root.join(name))?)?;
        }
    }
    Ok(())
}

pub async fn download(dir: &Path, model: SpeechModel, mut progress: impl FnMut(u8)) -> Result<()> {
    let client = reqwest::Client::builder().https_only(true)
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(45)).build()?;
    tokio::fs::create_dir_all(dir).await?;
    #[cfg(target_os = "linux")]
    ensure!(
        !RUNTIME.is_empty(),
        "This CPU needs a locally built speech runtime"
    );
    let files: Vec<PinnedFile> = RUNTIME.into_iter().chain([model_file(model)]).collect();
    let total = files.iter().map(|f| f.2).sum::<u64>();
    let mut received = 0;
    let mut percent = 0;
    for (name, url, size, hash) in files {
        let stage = dir.join(format!("{name}.part"));
        let dest = dir.join(name);
        let mut response = client.get(url).send().await?.error_for_status()?;
        let mut file = tokio::fs::File::create(&stage).await?;
        let mut digest = Sha256::new();
        let mut count = 0;
        while let Some(bytes) = response.chunk().await? {
            count += bytes.len() as u64;
            ensure!(count <= size, "Unexpected size for {name}");
            digest.update(&bytes);
            file.write_all(&bytes).await?;
            let current = ((received + count) * 100 / total) as u8;
            if current != percent { progress(current); percent = current; }
        }
        file.flush().await?;
        drop(file);
        ensure!(count == size && format!("{:x}", digest.finalize()) == hash,
            "Could not verify {name}. Retry the download.");
        if name.ends_with(".whl") {
            let (source, root) = (stage.clone(), dir.to_owned());
            tokio::task::spawn_blocking(move || unpack(&source, &root)).await??;
            tokio::fs::remove_file(stage).await?;
        } else {
            tokio::fs::rename(stage, dest).await?;
        }
        received += size;
    }
    for name in REQUIRED {
        ensure!(dir.join(name).is_file(), "Missing {name} in voice pack");
    }
    Ok(())
}

#[tokio::test]
#[ignore = "Downloads the pinned voice pack (333 MB)"]
async fn verify_voice_pack() -> Result<()> {
    let path = std::env::temp_dir().join(format!("buadive-voice-test-{}", std::process::id()));
    std::fs::create_dir(&path)?;
    download(&path, SpeechModel::Moonshine, |p| if p % 10 == 0 { println!("{p}%"); }).await?;
    check_pack(&path, SpeechModel::Moonshine)
}

#[cfg(test)]
fn check_pack(path: &Path, model: SpeechModel) -> Result<()> {
    let mut cfg = VoiceConfig::default();
    configure(&mut cfg, path, model);
    let engine = buadive_voice::TranscribeEngine::load(Path::new(&cfg.transcribe_dll_path),
        Path::new(&cfg.stt_model_path), 2, false)?;
    println!("Loaded transcribe {}", engine.version());
    drop(engine);
    let vad = buadive_voice::VadEngine::load_or_fallback(Path::new(&cfg.vad_model_path), 512, 32);
    assert_eq!(vad.label(), "Silero Neural VAD");
    Ok(())
}


#[test]
#[ignore = "Requires a local BUA_DIVE_TEST_PACK directory"]
fn verify_existing_pack() -> Result<()> {
    let path = PathBuf::from(std::env::var("BUA_DIVE_TEST_PACK")?);
    let model = SpeechModel::ALL.into_iter().find(|m| path.join(m.file_name()).is_file())
        .context("No speech model in BUA_DIVE_TEST_PACK")?;
    check_pack(&path, model)
}

#[test]
fn every_speech_model_has_a_pinned_download() {
    for model in SpeechModel::ALL {
        if model.is_online() {
            assert_eq!(download_mb(model, true), 0);
            assert!(model.installed_path().is_some());
            continue;
        }
        let (name, url, size, hash) = model_file(model);
        assert!(url.starts_with("https://huggingface.co/") && url.ends_with(name) && !url.contains("/main/"));
        assert!(size > 100 << 20 && hash.len() == 64);
        assert_eq!(SpeechModel::from_path(name), model);
    }
    assert_eq!(download_mb(SpeechModel::Moonshine, true), 282);
    assert_eq!(download_mb(SpeechModel::GigaAm, true), 243);
    assert_eq!(download_mb(SpeechModel::Qwen3Asr, true), 562);
    assert_eq!(onejev_download_mb(), 751);
    assert_eq!(reflex_download_mb(), 378);
    assert_eq!(vision_download_mb(), 620);
    for (name, url, size, hash) in ONEJEV_FILES.into_iter().chain(REFLEX_FILES).chain(DIVE_VISION_FILES) {
        assert!(url.starts_with("https://huggingface.co/") && url.ends_with(name) && !url.contains("/main/"));
        assert!(size > 0 && hash.len() == 64);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SPEECH: PinnedFile = (
    "speech.whl",
    "https://files.pythonhosted.org/packages/dd/91/ef1aaf3a0c59aab00cee9c0c7fc86491684b0d2a8f290a9a9fb9b34eed43/transcribe_cpp_native-0.6.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    22884839,
    "3e3bad2ba39de3ba6ebd3e9bee2a7a8bc50cf90e016394ba5be4d9703af90fbb",
);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const ONNX: PinnedFile = (
    "runtime.whl",
    "https://files.pythonhosted.org/packages/a3/81/55845186c20cba59f614991f4065dea148e48eeb9749893768c85ce64327/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
    27780211,
    "99e1074c4b2197accd5073052a465361be17b89c093b8ffb6e6bd8f986c52df8",
);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const SPEECH: PinnedFile = (
    "speech.whl",
    "https://files.pythonhosted.org/packages/17/b6/905482118cf5a6ea1a26fd59ef6aa3aa80f12b9d0e30ca9e08ab2aa04557/transcribe_cpp_native-0.6.0-py3-none-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
    18510152,
    "31e6657b3d9f10c2feb9a2b5988f08dda54ffd6c055c583bce774ab9ebc5f789",
);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const ONNX: PinnedFile = (
    "runtime.whl",
    "https://files.pythonhosted.org/packages/4a/8f/1e43fb994513c7c7a9c6965272ef89d963c1bd4080993a6267bf913701d1/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_aarch64.whl",
    23196724,
    "e36c187006e7a7c8b8d6d57f1a209dd63f52430dca6c282b177718ad6b841054",
);
#[cfg(target_os = "linux")]
const REQUIRED: [&str; 4] = [TRANSCRIBE_LIB, ONNX_LIB, "libggml.so", "libggml-base.so"];
#[cfg(target_os = "linux")]
fn library_name(name: &str) -> Option<&str> {
    if name.starts_with("libonnxruntime.so.") {
        return Some(ONNX_LIB);
    }
    (name == TRANSCRIBE_LIB || name.starts_with("libggml") && name.ends_with(".so")).then_some(name)
}
