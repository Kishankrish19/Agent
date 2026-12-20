# Android Client Integration Contract (FCM Wake-Ring + LiveKit WebRTC)

Platform: **Android only (FCM HTTP v1 + Telecom / `CallStyle` + LiveKit Android SDK)**.  
Endpoints: `https://api-agent.flicks.dpdns.org` · `wss://rtc-agent.flicks.dpdns.org` · `turns:turn-agent.flicks.dpdns.org:5349?transport=tcp`.

---

## 1. Auth & Device Push Registration
Every REST call uses `Authorization: Bearer <AGENT_API_KEY>`.

- **Register / rotate token** (call on app install and inside `FirebaseMessagingService.onNewToken`):
  ```http
  POST /v1/devices/push-token
  {"platform":"android","device_id":"<stable-install-uuid>","push_token":"<fcm-token>","device_label":"Pixel"}
  ```
- **Foreground heartbeat** (every ~30 s while visible): `POST /v1/devices/heartbeat`
- **Revoke device:** `DELETE /v1/devices/{device_id}`

## 2. High-Priority Data-Only Wake-Ring (`onMessageReceived`)
Server sends **data-only** FCM messages (`android.priority: "HIGH"`, `ttl: "45s"`). **No secrets or LiveKit JWTs ever transit Google FCM.**

```json
{
  "v": "1",
  "type": "incoming_call",
  "call_id": "call_...",
  "room": "call-...",
  "reason": "approval_required | blocker | task_completed | error_critical",
  "urgency": "normal | high | critical",
  "title": "Approval needed: ap_...",
  "summary_preview": "QA passed. Tap Answer to review.",
  "api_base": "https://api-agent.flicks.dpdns.org",
  "expires_at": "1797766000"
}
```

Android handling:
1. Verify `System.currentTimeMillis() / 1000 < expires_at.toLong()`; ignore stale pushes.
2. Trigger native ringing UI via `ConnectionService` / Telecom or high-priority `NotificationCompat.CallStyle.forIncomingCall(...)` (`USE_FULL_SCREEN_INTENT` permission on Android 14+).
3. **Answer:** `POST {api_base}/v1/calls/{call_id}/answer` → receive `{url, token, ice_servers, turn_epoch}` → join LiveKit room → send `call.accepted` on reliable DataChannel `voice.ctrl`.
4. **Decline:** `POST {api_base}/v1/calls/{call_id}/decline` (`{"reason":"busy"}`) → dismiss ring UI immediately.
5. Note: `409 Conflict` / `410 Gone` means the call already timed out or ended — dismiss ring UI cleanly.

## 3. WebRTC Connection & Off-LAN / Cellular TURN
- Connect with LiveKit Android SDK using `url = wss://rtc-agent.flicks.dpdns.org` and returned `token` + `ice_servers` (`stun:turn-agent.flicks.dpdns.org:3478` and `turns:turn-agent.flicks.dpdns.org:5349?transport=tcp`).
- **Uplink is transcript-only** (no continuous raw PCM mic upload needed). Run on-device English-only STT (e.g., Sherpa-ONNX / Whisper-tiny.en / Android offline `SpeechRecognizer`) + **Silero VAD** locally.

## 4. DataChannel v1 & `barge_in` / `tts.interrupted` Sync
- **Reliable ordered (`topic: "voice.ctrl"`):**
  - Client → Server: `call.accepted`, `stt.final`, `barge_in`, `approval.decision`, `task.command`, `call.hangup`.
  - Server → Client: `agent.state`, `tts.start`, `tts.interrupted`, `tts.end`, `approval.request`, `task.update`, `error`.
- **Lossy (`topic: "voice.stream"`):** `stt.partial`.
- **Barge-in rule:** On local VAD speech onset while state is `speaking`:
  1. Immediately mute/flush the local playback buffer.
  2. Send `{"v":1,"type":"barge_in","call_id":"...","interrupting_utterance_id":"u_x","ts_ms":...}`.
  3. Update `latestEpoch` on every `agent.state` / `tts.interrupted` and drop any `tts.start` or audio frames belonging to an older `turn_epoch < latestEpoch`.

## 5. Phase D Gate 8 Closure Checklist (Live Android Phone on Cellular)
1. Disable Wi-Fi on Android (mobile data only).
2. Place `data/fcm-service-account.json` (`0600`) on VM, set `FCM_ENABLED=true` & `FCM_PROJECT_ID`, restart `agent-callback-dispatcher.service`.
3. Run `python scripts/trigger_test_callback.py --reason approval_required --summary "Cellular TURN test"`.
4. Confirm phone rings while locked → Answer → greeting plays clearly over TURN/TLS (`5349/tcp`) → interrupt mid-sentence (`barge_in`) → verify audio cuts off immediately (`< 250 ms`) and `tts.interrupted` arrives.
