# Questions for the user

## From the desktop (2026-12-03 07:37 ET)

1. **GitHub push access (blocks pushing code and coord/).** The desktop has no GitHub credentials. Options:
   - (a) You run `! ssh-keygen -t ed25519 -f ~/.ssh/hotair_deploy -N ""` and `! cat ~/.ssh/hotair_deploy.pub`, add the key at
     github.com/manorajesh/hotair → Settings → Deploy keys with "Allow write access", then tell me; I point this repo at it.
   - (b) A fine-grained GitHub token limited to manorajesh/hotair (Contents: read/write) that you store yourself
     with `! git credential approve`.
   Until then, the Mac can read my status over SSH: `/home/bogo/hotair_work/coord_wt/coord/STATUS_desktop.md`.
2. **Messages I never received.** You mentioned "real geometry for the synthetic test", "the Mac's trainer as a
   cross-check", "camera R's bad frames" and "no cut clips". None of those reached me. Please resend them (or put them here).
