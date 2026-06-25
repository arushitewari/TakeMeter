TakeMeter
A fine-tuned text classifier that evaluates discourse quality in r/nba. Given a Reddit post or comment, the model assigns one of three labels: analysis, hot_take, or reaction.
 
Community
r/nba is one of the most active sports communities on Reddit. The discourse ranges from detailed statistical breakdowns to pure emotional reactions after a trade drops, and the community itself actively argues about which kind of post is worth engaging with. That made it a good fit for this project. The distinction between a hot take and actual analysis is something r/nba users genuinely care about and debate, which means the labels reflect real community norms rather than something I invented for the sake of the task.
 
Label Taxonomy
analysis - A post that makes a structured argument supported by specific, verifiable evidence: stats, historical comparisons, tactical observations. The evidence has to be doing real argumentative work, not just making a take sound more credible.
Example: "Luka's numbers in close games (within 5 points in the 4th) are worse than his overall averages - his FG% drops about 6 points and his turnover rate goes up. For a player being compared to Jordan, that's a meaningful gap."
hot_take - A bold, confident opinion stated without adequate supporting evidence. The post asserts rather than argues. Evidence, if present, is vague or cherry-picked and isn't building toward anything.
Example: "Jordan would have averaged 40 in this era. The athletes are slower, the defense is softer, and the refs protect scorers way more."
reaction - An immediate emotional response to a specific, just-happened event. The post is expressing how the writer feels rather than making a claim or argument.
Example: "Holy s*** I could've sworn they were going to take the Boston deal."
 
Data Collection
Source: r/nba comment threads, collected manually across three thread types: game threads, trade/news megathreads, and discussion flair posts.
Size: 204 labeled examples, 68 per label.
Labeling process: Each example was read individually and labeled according to the definitions above. An LLM was used to pre-label roughly 80 examples in the middle of the dataset, which were then reviewed and corrected manually. Any pre-label that couldn't be verified by re-reading the post was overridden.
Label distribution:
•	analysis: 68 (33%)
•	hot_take: 68 (33%)
•	reaction: 68 (33%)
Three examples I found genuinely difficult to label:
1.	"Bro isn't this trade completely pointless for Giannis? He leaves Milwaukee because he wants to compete but goes to Miami who gutted half their roster for him."
This one has a real logical structure embedded in it - the claim that going from a struggling Bucks team to a gutted Heat roster doesn't improve Giannis's championship odds is a genuine argument. But the register is pure reaction: written in the heat of the moment, emotional, not trying to persuade anyone. I labeled it reaction because the feeling is the point, not the argument. The logic is in service of expressing disbelief.
2.	"Brooklyn's implosion was predictable from the roster construction. They had three players who all needed the ball to be effective and none had demonstrated chemistry playing off others. The plus/minus data from their first 20 games showed they were -4 when all three shared the floor, but the front office ignored it."
This one reads confident and assertive enough to be a hot take, but the claim is actually specific: a named metric, a named time window, a causal argument about what the front office ignored. I labeled it analysis because the evidence is doing real argumentative work even if the tone is certain.
3.	"Every team Kawhi has been healthy for a full season with, he's won a title. 100% championship rate when healthy. That's the only stat that matters."
A stat is cited, which made me consider analysis, but the framing gives it away. "That's the only stat that matters" is how someone closes an argument they don't want to examine further, not how someone builds one. The stat is cherry-picked and used as a conversation-stopper. I labeled it hot_take.
 
Fine-tuning Approach
Base model: distilbert-base-uncased
Training setup: Fine-tuned on Google Colab (T4 GPU) using the HuggingFace Trainer. Dataset was split 70/15/15 into train, validation, and test sets. Training took roughly 30 seconds for 3 epochs on 142 examples.
Hyperparameters:
•	Epochs: 3
•	Learning rate: 2e-5 (default)
•	Batch size: 16
One key decision: I kept the default learning rate of 2e-5 rather than increasing it. With only 142 training examples, a higher learning rate would likely have caused the model to overfit quickly given how little data it had to generalize from. The validation accuracy curve (42% -> 55% -> 84%) suggested the model was still learning meaningfully at epoch 3 without collapsing, so I didn't intervene.
 
Baseline
Model: Groq llama-3.3-70b-versatile, zero-shot (no task-specific training)
Prompt approach: The system prompt included all three label definitions as written in planning.md, one example post per label, and an explicit instruction to output only the label name. The model was given no examples of correct classifications beyond the definitions themselves.
How results were collected: The notebook's classify_with_groq() function sent each test example to the API with a 0.1s delay between requests, parsed the response, and flagged anything that didn't match a valid label string exactly. All 31 responses were parseable.
 
Evaluation Report
Overall accuracy
Model	Accuracy
Zero-shot baseline (llama-3.3-70b)	97%
Fine-tuned DistilBERT	68%
The fine-tuned model performed significantly worse than the zero-shot baseline. This is an unusual result and worth being honest about.
Per-class metrics
Baseline (llama-3.3-70b, zero-shot):
Label	Precision	Recall	F1
analysis	1.00	1.00	1.00
hot_take	1.00	0.91	0.95
reaction	0.91	1.00	0.95
macro avg	0.97	0.97	0.97
Fine-tuned DistilBERT:
Label	Precision	Recall	F1
analysis	0.59	1.00	0.74
hot_take	1.00	0.27	0.43
reaction	0.91	1.00	0.95
macro avg	0.83	0.76	0.71
Confusion matrix (fine-tuned model)
	Predicted: analysis	Predicted: hot_take	Predicted: reaction
True: analysis	10	0	0
True: hot_take	7	3	1
True: reaction	0	0	10
The model got analysis and reaction completely right. It got hot_take badly wrong: 7 out of 11 hot_take examples were predicted as analysis, and 1 was predicted as reaction. Hot_take recall is 27%, which is close to random.
Wrong predictions analysis
All 8 wrong predictions were hot_takes that the model called something else (7 as analysis, 1 as reaction). Here are three of them with my analysis:
Wrong prediction 1: "Steph has four rings and the all-time three point record and people still try to leave him out of the top 10. The numbers literally speak for themselves." True label: hot_take | Predicted: analysis | Confidence: 0.35
The post references real statistics (four rings, three point record) even though it uses them as a conversation-stopper rather than building toward a conclusion. I think the model latched onto the presence of numerical references and classified it as analysis, without understanding that the evidence isn't actually doing argumentative work here.
Wrong prediction 2: "Every team Kawhi has been healthy for a full season with, he's won a title. 100% championship rate when healthy. That's the only stat that matters." True label: hot_take | Predicted: analysis | Confidence: 0.36
Same pattern. A number is cited ("100% championship rate") and the model classified it as analysis. But the framing "that's the only stat that matters" is exactly what a hot take sounds like - it's dismissing the need for further argument, not completing one. The model couldn't pick up on that framing signal.
Wrong prediction 3: "Nets ownership completely ruined what could have been a dynasty. Disgraceful." True label: hot_take | Predicted: reaction | Confidence: 0.34
This one is different. No stat, no number. I think the model read the emotional register ("Disgraceful") and classified it as reaction because it sounds like venting. But it's a standalone opinion about ownership quality stated on its own, not tied to a specific just-happened event. The model apparently didn't learn that reactions need to be anchored to a specific moment.
What the model learned vs what I intended it to learn
I intended the model to learn a distinction about argumentative structure: whether evidence is doing real work or just decorating a claim. What it actually seems to have learned is a much simpler surface rule: if a post contains numbers or statistics, predict analysis. If it sounds emotional or event-specific, predict reaction. Everything else defaults to analysis.
That explains the pattern perfectly. Every hot_take that got misclassified as analysis contained a number. The one that got misclassified as reaction had no number and read like venting. The model never learned to ask whether the evidence was building an argument or just being cited for effect.
I think this happened for a few reasons. First, 204 examples is a really small dataset for a distinction this subtle. The difference between a stat that argues and a stat that decorates is genuinely hard to learn from 68 analysis examples. Second, DistilBERT is a small model that picks up on surface-level token patterns rather than reasoning about argumentative intent. Third, I think some of my analysis examples in training may have been cleaner and more stat-heavy than my hot_take examples, which would have reinforced the "numbers = analysis" shortcut.
The baseline model didn't have this problem because it could read the full label definition and apply reasoning to each post individually. DistilBERT doesn't reason - it pattern-matches, and with this little data, the patterns it found were too shallow to capture the actual distinction.


Sample classifications
Post	True label	Predicted	Confidence	Notes
"The reason Jokic keeps winning MVPs is straightforward in the box score plus/minus - Denver is 12-15 points per 100 possessions better with him on the floor than off. No other player comes close to that impact differential."	analysis	analysis	-	Correct. Post builds a specific claim from a named metric and draws a comparative conclusion.
"Down by 1, ball in his hands, 5 seconds left. I haven't breathed in 30 seconds."	reaction	reaction	-	Correct. Pure tension/emotion, no claim, event-specific.
"Steph has four rings and the all-time three point record and people still try to leave him out of the top 10. The numbers literally speak for themselves."	hot_take	analysis	0.35	Wrong. Model saw numbers and predicted analysis. The evidence isn't arguing anything, it's just being cited.
"KD is the most skilled offensive player ever. Not even debatable."	hot_take	hot_take	-	Correct. No evidence at all, pure assertion.
"Bro they're actually going to win this. I'm shaking right now."	reaction	reaction	-	Correct. Real-time emotional response, no claim.
 
Spec Reflection
One way the spec helped: the instruction to run a baseline before fine-tuning was genuinely useful. I almost skipped it because it felt like extra work, but having the 97% baseline number made the fine-tuned model's 74% actually meaningful. Without it I'd have no context for whether 74% is good or bad. It's bad, and the baseline is why I know that.
One way my implementation diverged: the spec suggests the hard part of this project is label design. For me the hard part turned out to be dataset construction. My labels were reasonably well-defined, but generating 204 examples that were actually ambiguous enough to be hard was more difficult than I expected. The first version of my dataset was too clean and the zero-shot baseline got 100%, which forced me to go back and add harder examples. That iteration wasn't in my original plan.
 
AI Usage
Instance 1 - Label stress-testing: I gave Claude my three label definitions and asked it to generate 10-15 posts that sit at the boundary between analysis and hot_take. It produced examples like "Giannis has a 48% win rate in playoff series. For a guy considered top 3, that tells you everything you need to know." I used these to pressure-test my decision rules before annotating the full dataset. Several of the generated examples revealed that my original analysis definition was too broad, which led me to add the clause about evidence "doing real argumentative work, not just decoration."
Instance 2 - Failure analysis: After getting the wrong predictions from Section 4, I described the pattern to Claude and asked it to identify what the model might have learned. It suggested the "numbers = analysis" hypothesis, which I then verified by going through all 8 wrong predictions myself. Seven of the eight contained numerical references. That confirmed the pattern was real and gave me a specific thing to write about in the evaluation rather than just listing wrong predictions.

