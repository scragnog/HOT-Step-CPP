# Remote login is on by default

**On this PC**, use localhost as before. **On a phone or laptop**, log in
once per browser with a code from [Settings > Remote access](user/studios/settings.md#remote-access).
Approve the request on the PC. The login lasts 30 days. Remote scripts need
a tool token from the same page.

**Docker and RunPod** need a private random `HOTSTEP_SETUP_KEY` of at least
20 characters for the first login. Set it at runtime and recreate the
container. RunPod also needs `CORS_ORIGINS=https://<pod-id>-3001.proxy.runpod.net`
with your pod ID.

**RunPod users**, please try the [one-minute check](dev/runpod.md#one-minute-login-check).
Our tests simulate the proxy headers. We haven't tested a real pod. Before
logging in, open the pod in a private window. Expect the login page and a
401 from `/api/songs`. Stop the pod if you can get in without logging in.
Please [report the result on GitHub](https://github.com/scragnog/HOT-Step-CPP/issues)
without posting your address or secrets.

**Training workers** that previously had no token now refuse the controlling
PC. Set the same secret on both PCs using `WORKER_TOKEN` on the worker and
`TRAINING_WORKER_TOKEN` on the controller, or the worker's named entry in
[`TRAINING_WORKER_TOKENS`](dev/config.md#training-workers). Existing matching
tokens keep working.

**To restore the old rules**, set `HOTSTEP_REMOTE_LOGIN=off` in `.env` and
restart. Anyone who can reach the app then has full control. Never do this
on a pod.
