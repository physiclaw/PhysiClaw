# PhysiClaw

**An AI agent that physically operates a phone the way you do.**

[English docs](https://docs.physiclaw.ai/en/) · [Demo video](https://youtu.be/YJ1O6gW0KVw) · [Assembly video](https://youtu.be/Acmta1kzEko)

[中文文档](https://docs.physiclaw.ai/zh/) · [演示视频](https://b23.tv/jnegfgC) · [装配视频](https://www.bilibili.com/video/BV1b7av68E77/)

PhysiClaw watches the screen through a camera and uses a stylus to tap and
swipe. There's nothing to install on the phone, and PhysiClaw doesn't
need an ADB cable or OAuth access to your apps.

You can ask it to order takeout, shop for groceries, book a ride, pay a bill,
or reply to a message.

## Why a physical body?

Many everyday apps have no public API, and some flag input from automation
tools. With a physical stylus, PhysiClaw can use the same buttons, menus, and
keyboards you do.

## How it works

PhysiClaw has a dedicated phone and its own WhatsApp account. Add it as a
contact and send it a message in your own words.

```text
Order a latte on DoorDash.
What's the weather tomorrow?
Buy milk and eggs on Instacart.
```

The runtime wakes the agent when a scheduled task is due or a new message
lights up the screen. When you send a request, the agent unlocks the phone,
reads your message, and gets to work. It asks for confirmation before taking
sensitive actions such as making a payment. When it's done, it replies with
the result, saves its memory, and exits until the runtime wakes it again.

## Getting started

You'll need the PhysiClaw arm and camera, plus an **iPhone** for the
arm to operate.

The `physiclaw` CLI runs on macOS, Windows, and Linux.

```bash
# Install the CLI (uv + Python 3.12 + physiclaw)
curl -fsSL https://physiclaw.ai/install.sh | bash
# Windows: iwr -useb https://physiclaw.ai/install.ps1 | iex

physiclaw models key <provider>        # add your LLM API key
physiclaw models use <provider/model>  # pick the model the agent runs on
physiclaw doctor                       # check your environment
physiclaw                              # start the server
```

The server opens the hardware setup wizard, then runs the agent.

## License

The [MIT license](LICENSE) covers both the hardware CAD code and the agent software.
