---
name: login-and-verification
description: "Handle login pages, captchas, SMS codes, payment and identity verification by handing control to the user."
metadata:
  kind: flow
  version: "1"
  status: verified
  keywords: "登录, 验证码, 扫码, 支付, 实名, login, sign in, captcha, verification, password"
---

# Login, captcha and payment

- Never type, read or store passwords, verification codes, ID numbers or payment information.
- When the page asks the user to log in, scan a QR code, solve a captcha, verify identity or pay: call agent_request_takeover with a short reason in Chinese (e.g. "请登录后继续"). After control comes back, call browser_snapshot and check that the step is really done (e.g. the account name is shown).
- Judge the login state only from the current page (e.g. "登录" button vs. account name), never from earlier pages or assumptions.
- If the user does not complete the step, finish with status "blocked" and say what is missing.
