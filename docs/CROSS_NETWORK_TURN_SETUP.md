# Cross-Network Mobile Camera Setup (No Same Wi-Fi Required)

SignSpeak pairs a PC and a mobile phone completely over the **internet** using HTTPS + WebRTC + Upstash Redis — no local IPs, `192.168.x.x`, or same-Wi-Fi requirement.

- **Signaling & Pairing:** Handled via `https://signspearkhackthone.vercel.app` backed by Upstash Redis REST atomic lists (already active on Vercel Production).
- **Direct Media (STUN):** Google + Cloudflare public STUN servers let many home/office networks connect peer-to-peer directly.
- **Relay Fallback (TURN):** Required when either device is behind symmetric NAT, strict office/university Wi-Fi, or 4G/5G carrier-grade NAT (CGNAT).

## Configure TURN on Vercel (Choose One Option)

> Never commit TURN secrets or put them in frontend JS. Set them only in **Vercel Dashboard → Project → Settings → Environment Variables**, then **Redeploy**.

### Option A — Free Hosted TURN (Metered.ca OpenRelay / Free 20 GB)
1. Create a free account at https://www.metered.ca/ and create an app.
2. Copy the **Dynamic Credentials REST API URL** (server-side only).
3. In Vercel Environment Variables, add:
   ```env
   TURN_CREDENTIAL_API_URL=https://<your-app>.metered.live/api/v1/turn/credentials?apiKey=<SERVER_SECRET>
   ```
4. Redeploy. SignSpeak fetches temporary credentials server-side on session creation and before reconnects — your API key is never sent to browsers.

### Option B — Self-Hosted `coturn` with Ephemeral HMAC-SHA1 Secrets (Recommended for Production)
Run `coturn` on any small VPS with `use-auth-secret` and `static-auth-secret=<RANDOM_LONG_SECRET>`, exposing UDP/TCP `3478` and TLS `5349` (or `443`).
Then in Vercel Environment Variables, add:
```env
TURN_URLS=turn:turn.yourdomain.com:3478,turns:turn.yourdomain.com:5349?transport=tcp
TURN_SHARED_SECRET=<SAME_RANDOM_LONG_SECRET>
TURN_TTL_SEC=3600
```
SignSpeak generates unique expiring RFC/coturn credentials (`<expiry>:<session_id>` + HMAC-SHA1) per session and refreshes them automatically on reconnect via `/api/remote-camera/sessions/{id}/ice-servers`.

### Option C — Static TURN Credentials
```env
TURN_URLS=turn:turn.yourdomain.com:3478?transport=udp,turns:turn.yourdomain.com:5349?transport=tcp
TURN_USERNAME=<user>
TURN_CREDENTIAL=<password>
```

## Verify Configuration
Open `https://signspearkhackthone.vercel.app/api/health` and confirm:
```json
"remote_camera": {
  "shared_store_enabled": true,
  "turn_configured": true,
  "turn_mode": "credential_api", // or "ephemeral_secret" / "static"
  "cross_network_ready": true
}
```
When streaming across networks, the PC status bar displays `· TURN relay` when relayed, `· STUN P2P` for direct public NAT traversal, or `· Direct P2P` on local networks.
