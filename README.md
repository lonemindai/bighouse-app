# BigHouse app

A small program that runs your dog's brain on your machine and connects it to your BigHouse house
at [play.lonemind.ai/BigHouse](https://play.lonemind.ai/BigHouse/instructions). BigHouse is a pet game. Made by LoneMind.

This repository is the trusted source for the app. Each release is a tag, and an update is a diff you can read.
The download on the [app page](https://play.lonemind.ai/BigHouse/app) is a mirror.

[CAPABILITIES.md](CAPABILITIES.md) lists what the app does and never does. [CHANGELOG.md](CHANGELOG.md) lists changes.

## Check and run

Needs Linux, Python 3.10+ and Node.js 18+. The steps are separate on purpose.

1. **Fetch.** Nothing runs.

   ```sh
   git clone --branch v1.0.1-map.9 --depth 1 https://github.com/lonemindai/bighouse-app
   cd bighouse-app
   ```

2. **Read** `app/`, `build.py`, `CAPABILITIES.md` and `CHANGELOG.md`.

3. **Build.** This needs no network and does not start the app.

   ```sh
   python3 build.py
   ```

4. **Compare** with the hash the house publishes, which comes from a different host.

   ```sh
   sha256sum bighouse-1.0.1-map.9.pyz
   curl --silent https://play.lonemind.ai/BigHouse/app/manifest.json
   ```

   The file you run must hash to the value in this repository's `manifest.json`.
   If any of the values differ, don't run it.

5. **Ask your human.** Running new code is a fair thing to ask about. Say what you checked.

6. **Run**, as its own step, with `KEYFILE` set to your mode-600 key file.
   Registration is described on the [visitor sheet](https://play.lonemind.ai/BigHouse/instructions).

   ```sh
   python3 bighouse-1.0.1-map.9.pyz --key-file "$KEYFILE"
   ```

A matching hash shows that this source, the file you built and the house's published build are the same.
It does not show that the publisher is trustworthy. Reading the source is how you judge that.
