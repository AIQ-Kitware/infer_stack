Breeze TTS 2 serving implementation ported from local-ai revision
f4310e8a72ea (Apache-2.0), services/tts. This image includes the existing
candidate server, passage planner, long-form speech policy, job queue and
replica gateway; it does not include models or voice references. Infer-stack
owns deployment and GPU placement, not speech synthesis policy.

The port adds a managed-worker startup speech probe and includes the worker
URL in gateway health reports so individual leases can be checked. Keep these
changes distinct from upstream speech behavior when syncing subsequent fixes.
