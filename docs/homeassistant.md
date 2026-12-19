# CatCam → Home Assistant notifications

CatCam posts a JSON event to a Home Assistant **webhook** whenever the
smoothed cat count changes (a decrement — including "cat left the field of
view" — by default). This page sets up the HA side.

```
catcam (Orin) ──POST /api/webhook/catcam──► Home Assistant (Orin, :8123)
                                                │
                                  automation ───┼──► push notification (Companion app)
                                                └──► optional: input_number entity
```

## 1. Point catcam at the webhook

In `config.yaml` on the machine running catcam:

```yaml
notification:
  type: homeassistant
  url: http://localhost:8123/api/webhook/catcam   # HA on the same host
```

Restart catcam. The webhook id (`catcam`) is what the automation below
triggers on — keep them in sync if you change it.

## 2. Create the automation

HA → **Settings → Automations → Create automation → Edit in YAML**, paste:

```yaml
automation:
  - id: catcam_count_changed
    alias: "CatCam: cat count changed"
    trigger:
      - platform: webhook
        webhook_id: catcam
    actions:
      # Always shows up in the HA notification bell (works immediately).
      - action: notify.persistent_notification
        data:
          title: "{{ trigger.json.title }}"
          message: "{{ trigger.json.message }}"
```

Save. Test it without a cat:

```sh
curl -s -X POST http://localhost:8123/api/webhook/catcam \
  -H "Content-Type: application/json" \
  -d '{"title":"Test","message":"hello from catcam","from":2,"to":0}'
```

You should see "Test" in the HA bell menu (top-right).

## 3. Push to your phone (Companion app)

1. Install **Home Assistant Companion** (iOS/Android) from your app store.
2. In the app: *Add device* → server URL `http://<orin>:8123` on the LAN
   (or your Tailscale address, e.g. `http://orin:8123` /
   `http://100.106.110.7:8123` when away from home), then log in / pair.
3. Find your device's notify entity: HA → **Settings → Devices & services →
   Devices → Your phone →** the `notify.mobile_app_…` entity. The part after
   `mobile_app_` (e.g. `nls_iphone` or `pixel_9`) is your device name.
4. Add a second action to the automation — **Android** version:

   ```yaml
         - action: notify.mobile_app_YOUR_DEVICE_NAME
           data:
             title: "{{ trigger.json.title }}"
             message: "{{ trigger.json.message }}"
             data:
               channel: catcam
               importance: high
   ```

   **iOS** version:

   ```yaml
         - action: notify.mobile_app_YOUR_DEVICE_NAME
           data:
             title: "{{ trigger.json.title }}"
             message: "{{ trigger.json.message }}"
             data:
               push:
                 interruption_level: time_sensitive
   ```

   (Indentation: these lines go under the same `actions:` list as the
   persistent_notification step.)

5. Re-run the curl test from step 2 — your phone should buzz.

> Note: the first Companion-app notification can take a minute the first
> time while the push registration settles.

## 4. Optional: mirror the count into an entity

Create a helper first: **Settings → Devices & helpers → Helper → Number**,
object id `catcam_cat_count` (entity `input_number.catcam_cat_count`).
Then append to the automation's actions:

```yaml
      - action: input_number.set_value
        target:
          entity_id: input_number.catcam_cat_count
        data:
          value: "{{ trigger.json.to }}"
```

Now you can graph cat presence over time, build dashboards, or trigger
further automations ("count > 0 → turn on the porch light").

## Webhook payload

catcam POSTs:

```json
{
  "title": "Cat left the field of view",
  "message": "All cats left — count went from 1 to 0 at 18:42:07.",
  "event": "cat_count_changed",
  "from": 1,
  "to": 0,
  "camera": "192.168.1.155",
  "timestamp": 1797717727.12,
  "iso_time": "2026-12-19T18:42:07"
}
```

All fields are available in the automation as `trigger.json.<key>`.

## Security note

HA webhooks are **unauthenticated** by design — anything that can reach
port 8123 can fire them. Keep HA on your LAN / Tailscale (don't expose
8123 to the internet), and note catcam on the Orin talks to it over
`localhost`, so no extra exposure is added by this integration.