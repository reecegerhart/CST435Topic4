# Ethics and Risk

## The customer scenario
A campus operations team schedules outdoor events (orientation fairs, graduation rehearsals, a 5K, a night concert). The planner checks Forecast-It the day before and decides whether to rent tents or heaters, change the start time, or move indoors. The tool is a decision aid. It is not a weather service, and the model sees only the last 48 hours of temperature.

## Who is harmed by a confidently wrong forecast
- **Attendees.** A forecast of 24 °C that turns out to be 34 °C means no shade or water for a crowd; a forecast of 2 °C that turns out to be -6 °C means cold exposure for people in light clothes. Children, older adults, and people with heart or respiratory conditions are hurt first and worst.
- **Staff and volunteers**, who work longest outdoors setting up and tearing down.
- **The planner**, who is blamed for a decision the tool made look safe. A sharp attention chart can look like certainty, and the Failure Gallery shows the model is often sharply focused exactly when it is wrong (a front arrives that past temperature cannot reveal).
- **The operations budget**, through needless cancellations if the tool is wrong in the cautious direction.

## Guardrails (what the product does, and what it does not claim)
1. **Error band on every forecast.** The ±band is the 90th percentile of absolute validation error (`resid_q90`). Its limit is stated next to it: one width for every input, so it does not widen for unusual weather.
2. **Persistence reference.** Each run stores the MAE of "tomorrow = right now". A model that does not beat it is visible in the Baseline tab, and the weekly review can reject it.
3. **Attention is labelled as location, not certainty.** The UI says attention shows where the model looked, not how likely it is to be right.
4. **Input validation.** Exactly 48 finite numbers between -60 and 60 °C; strings, booleans and nulls are rejected rather than coerced, so a malformed feed cannot produce a plausible-looking forecast.
5. **Audit trail.** Every served forecast is logged with its run, so a weekly review can compare forecasts with what actually happened and retire a run that drifts.
6. **Human sign-off for safety-relevant calls.** Heat or cold advisories, evacuations and medical-tent decisions are out of scope and must use an official forecast. The Model Card says so.
7. **Fallback.** If the API is unreachable the UI says so and shows no number, rather than serving a stale one.
8. **Privacy by design.** Only a SHA-256 of each input window is stored, never the raw readings (see README, "Data persisted / not persisted").

## A Christian-worldview reflection: stewardship of model uncertainty
"Do not boast about tomorrow, for you do not know what a day may bring" (Proverbs 27:1). A forecaster is a machine for talking about tomorrow, so the verse is a standing instruction for how to build and present one. Scripture does not forbid planning (Proverbs 21:5 commends careful plans, and James 4:13-15 says to plan while saying "if the Lord wills"). What it forbids is speaking about the future with more certainty than we have.

Stewardship means that the people who rely on this tool are entrusted to us, and so is the truth about what the model knows. Presenting a single number with a confident heatmap would be a quiet form of boasting about tomorrow. So the product tells the truth in both directions. It shows its uncertainty: the error band, the persistence reference, the three failures. It also names what it hides: the band is constant, attention is not a probability, the model sees only past temperature, and the climate has changed since 2016. Honest limits are also a form of care for the neighbour (Matthew 22:39): the planner who knows the band can pack a shade tent, and the attendee who is not told "it will be 24 degrees" is not caught out at 34. Finally, humility about the model means keeping a human in charge: the tool advises, the planner decides, and where bodies are at risk an official forecast outranks us.
