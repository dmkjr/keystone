# Changelog

Release notes for each Keystone version, newest first. When a release pull request merges, the Release workflow publishes its section as the GitHub release. Notes for releases before 0.1.8 are on the [releases page](https://github.com/seeARMS/keystone/releases).

## 0.1.27

### Changelog

- Faces: Keystone now names a person by itself when it is at least 80% sure. The percentage can be set from 50% to 99%, or turned off, on the People page. This is on after upgrading and applies to new events only.
- Faces: Keystone learns new looks from very sure matches (95% or more, at most one an hour per person). Each learned photo is listed and can be kept or undone.
- Training API: new actions to change automatic naming, keep or undo learned photos, and report a wrong name by event. Older clients keep working.

## 0.1.26

### Changelog

- Settings: changing a service or its address now asks for the API key again, and a key set on the server is never sent to an address entered in the dashboard.

## 0.1.25

### Changelog

- New Settings page in the dashboard. Changes are saved over config.yaml, need the admin token, and are undone if Keystone cannot start with them.
- The camera list and camera count now include every camera seen in the last 7 days.

## 0.1.24

### Changelog

- Training API: connected systems can list recognized-people matches, continuing from the last match id they read.
- Training API: uploading a person photo now returns the file name it was stored under.

## 0.1.23

### Changelog

- Training: every tab, person and photo group now has its own link, so Back goes one step and reload keeps your place.
- Faces offered for naming are no longer refused when the saved crop measures slightly smaller or softer than the camera frame.
- Upstream refresh: the AI Port VA-API relay bitrate is now configurable (#531).

## 0.1.22

### Changelog

- New Training page: teach local models for vehicles, animals, packages and people from Protect event photos, with trial and live modes. It collects nothing until `web.admin_token` is set.
- New People page that names faces into the existing gallery.
- Upstream refresh through #529, including AI Port and worker fixes. Multi-site behavior is preserved.

## 0.1.21

### Changelog

- Upstream refresh: caption performance work (#490, #491, #492), per-camera allowlist (#489), a CUDA track for older GPUs (#474), AI Port relay restart when the first video keyframe never arrives (#498) and an animal match staleness fix (#468). Multi-site behavior is preserved.
- **Captain commits:** captain-fix: release 0.1.21 (version + changelog).

## 0.1.20

### Changelog

- Native Protect face snapshots now prefer comparable direct gallery matches, with a bounded AI Port retry, and exact face timestamps outside the main caption clip are recovered within the existing export deadline. Recognition thresholds, galleries and settings are unchanged.
- **Captain commits:** captain-fix: release 0.1.20 (version + changelog).

## 0.1.19

### Changelog

- Caption face matches now carry verified names across successive caption deliveries for the same event, scoped to site, camera and event. Overlapping deliveries are serialized and earlier names stay as event context only. Galleries and thresholds are unchanged.
- **Captain commits:** captain-fix: release 0.1.19 (version + changelog).

## 0.1.18

### Changelog

- Face recognition now prioritizes Protect's face timestamps and samples nearby frames within the existing clip, scan limit and time budget. Thresholds, galleries and configuration are unchanged.
- **Captain commits:** captain-fix: release 0.1.18 (version + changelog).

## 0.1.17

### Changelog

- Face recognition now uses the actual decoded frame times and the secondary frames already available from an event export, keeping scans inside the event bounds. The existing face gallery and match thresholds are unchanged.
- Includes upstream through eda5569 (#471).
- **Captain commits:** captain-fix: refresh from upstream/main (config.py redaction conflict resolved to upstream); merge fix/keystone-face-evidence; release 0.1.17 (version + changelog).

## 0.1.16

### Changelog

- Manage multiple Protect sites on one Keystone server: authenticated topology editing from the dashboard, independent control sessions per site and verified adoption status. The primary configuration is preserved and no cameras are enrolled automatically.
- Includes upstream through 069b8d4 (#465).

## 0.1.15

Adds `web.use_tls` so the dashboard can be served over TLS with the device certificate.

- **Dashboard over TLS:** Set `web.use_tls: true` to serve the dashboard over HTTPS with the device certificate, so site topology writes (which require a loopback peer or TLS) and `web.admin_token` work from another host such as an RMM server or tablet. The certificate is built independently of `ai_key`, so an AI-Port-only deployment no longer silently falls back to plain HTTP, and before the runner is set up so a certificate failure cannot leave a dangling runner. The certificate is self-signed: verify it before entering an admin token. Off by default.
- **Captain commits:** captain-fix: merge upstream/main (worker.py import union); merge feat/multi-site-routing.
