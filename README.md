# ASL coach for hands and face

A practice coach for beginner ASL learners that checks both the hands and the
face. In ASL the face carries grammar: raised brows mark a yes/no question,
furrowed brows mark a wh-question, and a head shake marks negation. Most
practice tools only look at the hands. This one looks at both.

Built for ForgeHacks, 21 to 27 December 2026. Work in progress.

## What is here so far

| Part | Where | What it does |
| --- | --- | --- |
| Live landmarks page | `web/index.html` | Tracks hands and face in the browser with MediaPipe and shows brow and head signals live. |
| Recording tool | `web/record.html` | Records short labelled clips of landmark points (never video) for the four facial markers and downloads them as JSON. |
| Facial marker rules | `web/markers.js` | Decides neutral, yes/no question, wh-question or negation from brow and head movement compared with the learner's own neutral face. No training data. |
| Test clip scoring | `web/evaluate.html` | Loads recorded clip files and shows how often the rules are right, with a confusion table and the reason for each miss. |
| Face model training | `training/train_face.py` | Trains a small model on clip files from the recording tool. Files passed to `--test` are never trained on. The rules stay as the fallback. |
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
!python asl-coach/training/train_hand.py --data /kaggle/input/asl-signs --out /kaggle/working/hand
```

The first run reads about 10,000 clips and caches the features, which takes a
few minutes. It prints accuracy on held-out signers after every epoch and
writes `hand_model.pt` and `metrics.json` to the output folder.

To check the pipeline without the real data:

```
pip install -r requirements.txt
python tests/make_fake_data.py /tmp/fake-asl
python training/train_hand.py --data /tmp/fake-asl --out /tmp/run --epochs 5 --held-out-signers 2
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

## Privacy and limits

- The recording tool keeps landmark points only. It never stores or sends video.
- Recordings use a code name, not a real name.
- This is a practice aid for beginners, not an interpreter and not a judge of fluent signing.
- Practice sentences come only from Deaf-led or qualified teaching material, each with a source link.
