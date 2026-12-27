# ASL coach for hands and face

A practice coach for beginner ASL learners that checks both the hands and the
face. Built for ForgeHacks, 21 to 27 December 2026.

**Try it in your browser, nothing to install:** https://on4roll.github.io/asl-coach/practice.html
(needs a webcam; everything runs on your device).

## At a glance

**The problem.** In ASL the face carries grammar: raised brows mark a yes/no
question, furrowed brows mark a wh-question, and a head shake marks negation.
A learner can make every sign correctly and still say the wrong thing. Of six
sign-learning tools whose public pages were read on 27 December 2026, one says
it checks hands only for now and the others do not mention the face.

**What it does.** Pick a sentence such as HUNGRY YOU? ("Are you hungry?"), see
how to sign it, and sign it to your webcam. The coach says which signs it found,
whether your face matched the sentence type, and what you actually said. Signed
with raised brows it reads as a question. Signed with a flat face, the same
hands read as a statement. Only landmark points are used and no video leaves
the device.

**The models.** MediaPipe (pre-trained by Google) finds the hand and face
points. Three small models were trained for this project:

| Model | Trained on | Result on people held out of training | In the app |
| --- | --- | --- | --- |
| Hand signs (25 signs) | Google Isolated Sign Language Recognition, 6,263 clips from 14 signers | About 85% on 1,827 clips from 4 signers (86.5% shipped; repeat runs 84.3% to 86.5%; chance 4%) | Scores your signs |
| Eyebrows (raised, furrowed, neutral) | RAVDESS Facial Landmark Tracking, 2,452 clips from 24 actors | 72.6% of frames on held-out actors (chance 33%) | Shown as an extra, not scored |
| Emotion (7 emotions) | The same RAVDESS data | 70.3% of clips on held-out actors (chance 14%) | Extra for HAPPY and SICK, not scored |

The face is scored by hand-written rules that compare your eyebrows and head
with your own neutral face. On 40 test clips from one person the rules read
40 of 40 and the trained eyebrow model read 29 of 40, so the rules do the
scoring. YOU is not in the sign data, so in HUNGRY YOU? it is checked by a
pointing rule, and it is not counted in the 25 signs or the 85%.

**Limits.**

- 25 signs and 17 practice sentences, quoted from Lifeprint with source links.
- The sentences have not yet been reviewed by a Deaf signer or ASL teacher.
- The 85% is for single-sign clips from the dataset, not live signing in sentences.
- The face check was tested on one person making deliberate faces, not while
  signing. It is not an accuracy figure for other people.
- The eyebrow and emotion scores are on actors speaking and singing, not signers.

The rest of this README is the technical detail.

## What is in the repo

| Part | Where | What it does |
| --- | --- | --- |
| Live landmarks page | `web/index.html` | Tracks hands and face in the browser with MediaPipe and shows brow and head signals live. |
| Recording tool | `web/record.html` | Records short labelled clips of landmark points (never video) for the four facial markers and downloads them as JSON. |
| Facial marker rules | `web/markers.js` | Decides neutral, yes/no question, wh-question or negation from brow and head movement compared with the learner's own neutral face. No training data. |
| Test clip scoring | `web/evaluate.html` | Loads recorded clip files and shows how often the rules are right, with a confusion table and the reason for each miss. |
| Face model training | `training/train_face.py` | Trains a small model on clip files from the recording tool. Files passed to `--test` are never trained on. The rules stay as the fallback. |
| Trained face models | `web/face_models.js`, `web/face_models.json` | A brow model (raised, furrowed, neutral per frame) and an emotion model (seven emotions per clip), run in the browser next to the rules. |
| RAVDESS training | `training/train_ravdess.py`, `training/face_features.py` | Trains both face models and scores them on actors held out of training. |
| Learn page | `web/learn.html`, `web/signs.js`, `web/replay.js` | Lists the 25 signs and four face markers with a link to the Lifeprint lesson for each, and replays one real recording per sign as a moving stick figure when `web/demo_clips.json` is present. |
| Replay export | `training/export_demo_clips.py` | Picks one clear clip per sign from the Kaggle data and saves it as a small landmark replay. |
| Practice round | `web/practice.html`, `web/practice.js` | Pick a sentence or a drill, sign it, and get the hands and the face checked together, with a plain reading of what you actually said and a timeline of signs against face. |
| Sentences | `web/sentences.js` | Practice sentences quoted from Lifeprint, each with its source link. Not yet reviewed by a signer. |
| Hand model in the browser | `web/hand_model.js` | Builds the model's input from MediaPipe landmarks and runs the trained network in plain JavaScript. A parity test checks it against Python. |
| Sign alignment | `web/align.js` | Scores short windows of a recording and places the expected signs on the windows that fit best, in order. |
| Sign list | `training/signs.json` | The 25 signs the hand model learns, picked from the Kaggle dataset's 250. |
| Data loader | `training/data.py` | Reads the Kaggle parquet clips and builds features the browser can also compute. |
| Hand model training | `training/train_hand.py` | Trains a small model and scores it on signers held out of training. |

## Run the web pages

The camera only works on `localhost` or `https`, so serve the folder:

```
cd web
python -m http.server 8000
```

Then open http://localhost:8000. Everything runs on your device. Nothing is uploaded.

## Train the hand model

The data is the [Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs)
competition set. Accept the competition rules first. The easiest way to train
is a Kaggle notebook with that competition added as input, internet on and a GPU:

```
!git clone https://github.com/ON4ROLL/asl-coach
!python asl-coach/training/train_hand.py --data /kaggle/input/competitions/asl-signs --out /kaggle/working/hand
```

The first run reads about 10,000 clips and caches the features, which takes a
few minutes. Signers are split three ways: the model trains on most of them,
the best epoch is picked on three validation signers, and the final score comes
from four test signers that played no part in either. It writes `hand_model.pt`,
`metrics.json` and `hand_model.json` to the output folder. Copy `hand_model.json`
into `web/` and the practice page starts checking signs.

Results on the 25 signs (9,506 clips from 21 signers, chance is 4%):

| Run | Model picked on | Test signers (1,827 clips) |
| --- | --- | --- |
| 21 Dec, width 128 | the test signers themselves | 86.8% (optimistic, since the same signers picked the epoch) |
| 24 Dec, width 128 | 3 validation signers (85.5%) | 83.1% |
| 24 Dec, width 192 | 3 validation signers (85.8%) | **86.5%** |

The width 192 model is the one in `web/hand_model.json`. It trained on 14
signers (6,263 clips). Its weakest signs on the test signers are HE/SHE/IT
(59%), GO (70%), WHY (75%), HAPPY (79%) and NOT (80%). These are scores on
single-sign clips from the dataset, not on a learner signing whole sentences at
a webcam.

### What each ingredient adds

![Bar chart of hand model accuracy with one ingredient removed at a time](docs/ablation.svg)

Each bar is the width 192 model trained again with one ingredient taken away
(`--without shape`, `location`, `motion` or `augment`) and scored on the same
four test signers. Hand shape matters most: without it accuracy falls from 84%
to 33%. Movement adds about 9 points and hand location about 3. Augmentation
shows no benefit on this test (86.7% without it, 84.3% with it). Two runs of
the full model scored 84.3% and 86.5%, so gaps of around 2 points are noise;
it stays in because it is meant to help with imperfect webcam windows, which
this test does not measure.

To check the pipeline without the real data:

```
pip install -r requirements.txt
python tests/make_fake_data.py /tmp/fake-asl
python training/train_hand.py --data /tmp/fake-asl --out /tmp/run --epochs 5 --held-out-signers 2 --validation-signers 2
```

## How the face is checked

The facial marker check uses rules, not a model trained on anyone's face. It
reads three signals from MediaPipe: brows raised, brows furrowed and head turn.
The learner first sets their neutral face, and every reading is compared with
that. A head shake of at least two swings is negation, brows held up is a
yes/no question, and brows held down is a wh-question. The thresholds live in
`RULES` in `web/markers.js` and are starting values until tuned on test clips.

Faces differ in how far the brows can move, and many people can raise them
much further than they can furrow them. So calibration has three short steps:
relaxed, brows raised, brows furrowed. The bar for each brow marker is then
half of that learner's own range, never harder than the standard bar.

The furrow has a second signal as well. The muscle that furrows the brows pulls
their inner ends toward each other, so the coach measures the gap between the
inner brow points as a share of the distance between the eyes. If that gap
narrows enough compared with the neutral face, it counts as a furrow even when
MediaPipe's own furrow score barely moves.

Recorded faces are used only to test the rules, never to train them. Check the
rule logic with `node --test tests/markers.test.mjs`.

## The practice round

`web/practice.html` puts the two halves together. The learner picks a sentence,
signs it, and the coach reports:

- **Hands.** The hand model was trained on clips of one sign each, so the
  recording is cut into short overlapping windows, every window is scored, and
  the signs the sentence asks for are placed on the windows that fit them best,
  in order. A sign counts as made at 50% confidence or more. If not, the coach
  says what it looked like instead.
- **Face.** The marker rules run over the stretch of time the hands were
  signing, so brows raised only before or after the sentence do not count.
- **What you actually said.** The signs the coach saw without being told what
  to expect, and what the face marked. Right signs with a relaxed face read as
  a statement, and the coach says so. It never invents a translation.
- **Timing.** A timeline of the signs against brows raised, brows furrowed and
  head shake.

Next to the camera, "How to sign it" shows each sign of the task: a replay of
one real recording with the chest and stomach marked (estimated from the
shoulders, since the data has no hips), a close-up of the hand so the handshape
is easy to read, and a short note on handshape, place and movement. Where the
lesson names a fingerspelling handshape (C, L, Y, S, W, F, V, flat hand), a
drawing of it is shown too: public domain drawings by wpclipart.com from
Wikimedia Commons, kept in `web/handshapes/`. The notes
are our own wording of what that sign's Lifeprint page says in its text. Where
the page shows something only in pictures, the note leaves it out and points
to the lesson instead of guessing.

Sentences come only from Lifeprint pages and carry their source link. The pages
found so far give questions only, so statements and negation are practised as a
drill: one sign with a chosen face marker, clearly labelled as a drill and not
a sentence. Signs in a sentence that are outside the 25 are shown in grey and
not checked.

## Tune the face thresholds on your own device

Record clips with the recording tool, load them on `web/evaluate.html` and
press "Suggest thresholds from these clips". The search runs in the browser, so
the clips never leave the device, and the result can be saved for that device.
"Copy a summary" gives the scores, the mix-up table and the miss reasons as
text with no face or hand points in it.

The brows are also measured from three dots on each brow: outer end, middle
and inner end. Each dot's height above the line through the eye corners is
taken as a share of the distance between the eyes, so it does not change when
the learner moves closer or further away. All three rising reads as raised
brows. The inner dot sinking compared with the outer one reads as a furrow.
The dots are drawn on the camera picture and their change from neutral is
shown on the live page. The bars (3.5% and 2% of the eye distance) are starting
values that have not been tuned on real faces yet.

## Train the face model

The trained face model is optional. It reads the same clip files the recording
tool makes, one file per person, and measures every signal against that
person's own neutral clips:

```
python training/train_face.py --train clips/friend_*.json --test clips/me.json --out runs/face
```

It holds each training person out in turn to show how well it carries over to
someone new, then reports the score on the test-only files. It should replace
the rules only if it beats them on the same test clips in `web/evaluate.html`.
To check the pipeline without real clips:

```
python tests/make_fake_clips.py /tmp/fake-clips
python training/train_face.py --train /tmp/fake-clips/clips_p[0-3].json --test /tmp/fake-clips/clips_p4.json --out /tmp/face
```

## Trained face models

Two small models are trained on [RAVDESS Facial Landmark Tracking](https://doi.org/10.5281/zenodo.3255102)
(2,452 clips of 24 actors, also on [Kaggle](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-facial-landmark-tracking)):

```
python training/train_ravdess.py --data <folder with the tracking CSV files> --out runs/ravdess --export web/face_models.json
```

| Model | Decides | Score on actors held out of training |
| --- | --- | --- |
| Brow | raised, furrowed or neutral, per frame | 72.6% of 130,932 frames (chance is 33%) |
| Emotion | neutral, happy, sad, angry, fearful, disgust or surprised, per clip | 70.3% of 2,452 clips (chance is 14%) |

What these numbers do and do not mean:

- The brow targets are OpenFace's automatic brow scores, not human labels, so the brow score measures agreement with that software.
- The actors are speaking and singing, not signing, and none of them is a learner in front of a laptop webcam.
- RAVDESS was tracked with OpenFace and the browser uses MediaPipe. Both are reduced to the same 68 face points and the same nine measurements, each taken relative to the person's own neutral face, but the scores above were not measured on MediaPipe output.
- The data has no head shakes, so negation always comes from the rule.

The rules stay the default. `web/evaluate.html` scores the rules and the brow model on the same recorded clips so they can be compared on a real learner. Emotion and grammar are separate things in ASL: raised brows mark a yes/no question, not surprise, so the emotion model is for matching affect to emotion signs such as HAPPY and SICK, not for grammar.

**Sign references and replay data.** The Learn page links to lessons at [Lifeprint](https://www.lifeprint.com/) by Dr. Bill Vicars and copies none of their pictures or videos. The stick figure replays are landmark excerpts from the [Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs) data (PopSign, by Georgia Tech, Deaf Professional Arts Network and Google), licensed CC BY 4.0.

**Licence of the trained models.** RAVDESS Facial Landmark Tracking is by Swanson, Livingstone and Russo (2019) and is licensed CC BY-NC-SA 4.0. `web/face_models.json` is derived from it and is shared under the same licence: non-commercial use, with credit, share alike. No RAVDESS data is in this repository.

## Privacy and limits

- The recording tool keeps landmark points only. It never stores or sends video.
- Recordings use a code name, not a real name.
- This is a practice aid for beginners, not an interpreter and not a judge of fluent signing.
- Practice sentences come only from Deaf-led or qualified teaching material, each with a source link.
- Finding signs inside a whole sentence has only been tested on made-up recordings so far, not on real continuous signing. The hand model learned from single-sign clips, so signs that run together may be missed.
- The sentence list has not yet been reviewed by a Deaf signer or ASL teacher, and the page says so next to each sentence.

## YOU is a rule, not a model sign

In the sentence HUNGRY YOU? the coach also checks YOU. The training data has
no clips of YOU, so it is not one of the model's 25 signs and is not in the
accuracy figure. It is checked by a rule on the hand points (`web/point.js`):
the index finger straight and aimed at the camera, the other fingers curled,
held for at least a fifth of a second. Sources for the sign: Lifeprint's
indexing page and Handspeak's YOU entry. The rule has been tested on made-up
hand points and tried live by one signer; it has not been measured on a set
of people.

## Face check on 40 clips from one person

The face rules were scored once on 40 clips recorded by one person with the
recording tool: 10 each of a neutral face, raised brows, furrowed brows and a
head shake. The rules read 40 of 40. The trained brow model (RAVDESS) read 29
of 40 on the same clips, which is why the coach scores with the rules and shows
the model only as an extra.

Limits: one person, deliberate faces held for the camera, not made while
signing, and the rules were set to that person's own neutral face. This shows
the rules work for one face in easy conditions. It is not an accuracy figure
for other people or for real signing. The clips stay on that person's device
and are not in this repository.
