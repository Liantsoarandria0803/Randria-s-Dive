# Randria's Dive

**Produced by Randria Industries · Liantsoa Randria**

Randria's Dive is a Rust desktop assistant that accepts typed or spoken commands and uses an AI provider to interact with desktop applications. It uses accessibility information and, when needed, screenshots to understand the current screen. The project supports Windows, macOS, and Linux builds.

This repository is a customized continuation of [BUA Dive](https://github.com/AliSharjeell/BUADive). The original and current copyright notices are preserved in [LICENSE](LICENSE).

## Current application state

- The application can run desktop tasks through a provider configured by the user. AI access is not bundled or unlimited; provider quotas, availability, and billing still apply.
- With Groq text access and Qwen3.8-27B selected, quota or model-access errors trigger fallback attempts to GPT-OSS 120B, GPT-OSS 20B, and Muse Spark Open. For image requests, Muse is tried first. If a text-only fallback is used, the screenshot is omitted and the app reports that limitation.
- Groq online speech recognition uses Whisper large-v3-turbo and can retry with Whisper large-v3. These are online services; the ASR models are not downloaded. An account-wide quota can still prevent both attempts.
- Closing the Companion window quits the application and runs the microphone and provider shutdown path instead of hiding the app in the tray.
- The repository contains source code, not prebuilt release binaries. Windows packaging is currently unsigned. macOS packaging is not notarized unless signing and notarization credentials are configured.

## Contributions by Liantsoa Randria

- Rebranded the application as Randria's Dive and updated its product, package, updater, and release metadata.
- Added Groq text-model fallback handling for quota and model-access errors, with user notices when a fallback drops screenshot input.
- Added online Groq ASR using Whisper large-v3-turbo with Whisper large-v3 as the fallback.
- Improved quota and microphone error handling so users get clearer feedback when a provider or audio input cannot be used.
- Changed window close behavior to quit the application and shut down its background services.
- Updated the Windows, macOS, and Linux packaging and GitHub release workflows for the Randria's Dive name.

## Installation

### Windows x64

Open PowerShell in the repository root with the Rust MSVC toolchain and Windows SDK installed. Run the packaging command there so build errors remain visible; the execution-policy bypass applies only to that PowerShell process:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\package.ps1

Run the generated setup executable:

    .\target\release\Randrias-Dive-Setup.exe

The setup window closes after copying the app to your per-user Programs folder and starting it. The generated portable executable is also available at:

    .\build\cargo\release\buadive.exe

Choose a provider in Settings and sign in or enter your own API key. For Groq speech recognition, add the Groq ASR key in Settings → Voice.

### macOS Apple Silicon

Requires macOS 14 or later and Xcode Command Line Tools. From the repository root, run:

    ./scripts/package-mac.sh

The script creates a DMG and ZIP under target/release. Configure a Developer ID and a notarization profile before building if you need a signed and notarized app.

### Linux

Install the packages and desktop dependencies listed in the [Linux setup guide](docs/linux.md), then run from the repository root:

    cargo build --locked --release -p buadive-app
    ./scripts/install-linux.sh

The launcher is installed in your user profile.

## License

MIT. See [LICENSE](LICENSE).
