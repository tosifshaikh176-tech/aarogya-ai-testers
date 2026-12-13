# Brief: Aarogya Mobile Android App

Read AGENT_BRIEF.md first: its tools, rules and final report all apply.

- Explore the Aarogya Mobile Android app (`com.aistudio.labmastererp.zqyfwm`) as a first-time diagnostic lab/clinic/staff user.
- Check first launch, startup speed, permission dialogs, onboarding/landing views, and Login / role selection flows reachable from the opening screen.
- Test form validation and error/empty states thoroughly: empty submits, invalid Lab ID/email/phone/password inputs, unexpected special characters/Unicode/long strings, and recovery after error.
- Check UI craftsmanship and mobile ergonomics across screens and dialogs:
  - Consistent horizontal margins, balanced card padding, no clipped or truncated labels, and no controls hidden behind the keyboard or system navigation bars.
  - Clear visual hierarchy, dark mode contrast, RTL layout mirroring, tablet space utilization, 200% font-scaling readability, and adequate touch-target size (`>= 48dp` with clear spacing between adjacent buttons).
- Check app backgrounding / relaunch state preservation and behavior under slow or flaky network conditions (spinners, retry/error feedback).
- Never enter real patient PII or real credentials; use synthetic test inputs only.
