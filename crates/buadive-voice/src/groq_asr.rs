use anyhow::{Context, Result, anyhow, ensure};
use std::time::Duration;

const TURBO_MODEL: &str = "whisper-large-v3-turbo";
const ACCURACY_MODEL: &str = "whisper-large-v3";
const ENDPOINT: &str = "https://api.groq.com/openai/v1/audio/transcriptions";
const SAMPLE_RATE: u32 = 16_000;

/// Transcribes a single 16 kHz mono utterance through Groq. No ASR model is downloaded.
pub(crate) fn transcribe(
    pcm: &[f32],
    api_key: &str,
    preferred_model: &str,
) -> Result<(String, Option<String>)> {
    let api_key = api_key.trim();
    ensure!(!api_key.is_empty(), "Groq ASR API key is missing. Add it under Settings → Voice.");
    ensure!(!pcm.is_empty(), "No microphone audio was captured for transcription.");

    let wav = encode_wav_16k_mono(pcm)?;
    let primary = if preferred_model.eq_ignore_ascii_case(ACCURACY_MODEL) {
        ACCURACY_MODEL
    } else {
        TURBO_MODEL
    };
    let fallback = if primary == TURBO_MODEL {
        ACCURACY_MODEL
    } else {
        TURBO_MODEL
    };
    match transcribe_model(&wav, api_key, primary) {
        Ok(text) => Ok((text, None)),
        Err(primary_error) if is_quota_error(&primary_error) => {
            match transcribe_model(&wav, api_key, fallback) {
                Ok(text) => Ok((
                    text,
                    Some(format!(
                        "Quota Groq atteint sur {primary} ; transcription basculée vers {fallback}."
                    )),
                )),
                Err(fallback_error) => Err(anyhow!(
                    "Quota Groq atteint sur {primary} et le modèle de secours {fallback} a échoué : {fallback_error:#}. Vérifie Groq Console → Limits et réessaie après la remise à zéro."
                )),
            }
        }
        Err(error) => Err(error),
    }
}

fn transcribe_model(wav: &[u8], api_key: &str, model: &str) -> Result<String> {
    let boundary = format!("----BUADiveGroqASR{:x}{:x}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos());
    let body = multipart_body(&boundary, wav, model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("Could not create the Groq ASR request runtime")?;
    runtime.block_on(async {
        let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(45))
        .build()
        .context("Could not create the Groq ASR HTTP client")?;
        let response = client
            .post(ENDPOINT)
            .bearer_auth(api_key)
            .header(reqwest::header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
            .body(body)
            .send()
            .await
            .context("Could not reach Groq Whisper ASR. Check internet and the Groq service status.")?;

        let status = response.status();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let reset_requests = response
            .headers()
            .get("x-ratelimit-reset-requests")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            let detail = if body.contains(api_key) {
                body.replace(api_key, "[REDACTED]")
            } else {
                body
            };
            if status.as_u16() == 429 {
                let wait = retry_after
                    .map(|value| format!(" Resets in {value}s."))
                    .or_else(|| reset_requests.map(|value| format!(" Resets in {value}.")))
                    .unwrap_or_default();
                return Err(anyhow!(
                    "Groq Whisper ASR quota/rate limit reached (HTTP 429).{wait}"
                ));
            }
            if status.as_u16() == 401 || status.as_u16() == 403 {
                return Err(anyhow!(
                    "Groq rejected the ASR key (HTTP {}). Replace it under Settings → Voice.",
                    status.as_u16()
                ));
            }
            let detail = detail.trim();
            return Err(anyhow!(
                "Groq Whisper ASR failed (HTTP {}){}",
                status.as_u16(),
                if detail.is_empty() {
                    String::new()
                } else {
                    format!(": {}", detail.chars().take(240).collect::<String>())
                }
            ));
        }

        let payload: serde_json::Value = response
            .json()
            .await
            .context("Groq Whisper ASR returned invalid JSON")?;
        let text = payload
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        Ok(text)
    })
}

fn is_quota_error(error: &anyhow::Error) -> bool {
    let message = format!("{error:#}").to_ascii_lowercase();
    message.contains("http 429") || message.contains("quota/rate limit reached")
}

fn multipart_body(boundary: &str, wav: &[u8], model: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(wav.len() + 420);
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n").as_bytes());
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n").as_bytes());
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"buadive-utterance.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

fn encode_wav_16k_mono(pcm: &[f32]) -> Result<Vec<u8>> {
    let data_len = pcm
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .context("Audio utterance is too large for a WAV upload")?;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36_u32 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in pcm {
        let sample = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_is_16khz_mono_pcm16() {
        let wav = encode_wav_16k_mono(&[0.0, 0.5, -1.0]).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1);
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), SAMPLE_RATE);
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 6);
        assert_eq!(wav.len(), 50);
    }

    #[test]
    fn empty_audio_and_key_are_rejected_without_network_access() {
        assert!(transcribe(&[], "key", TURBO_MODEL).unwrap_err().to_string().contains("No microphone audio"));
        assert!(transcribe(&[0.0], " ", TURBO_MODEL).unwrap_err().to_string().contains("API key is missing"));
    }

    #[test]
    fn multipart_request_contains_groq_model_and_audio_file() {
        for model in [TURBO_MODEL, ACCURACY_MODEL] {
            let body = multipart_body("test-boundary", b"wav bytes", model);
            let text = String::from_utf8_lossy(&body);
            assert!(text.contains(&format!("name=\"model\"\r\n\r\n{model}")));
            assert!(text.contains("name=\"response_format\"\r\n\r\njson"));
            assert!(text.contains("filename=\"buadive-utterance.wav\""));
            assert!(text.ends_with("\r\n--test-boundary--\r\n"));
        }
    }
}
