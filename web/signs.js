// The 25 signs the coach knows, with a teaching reference for each.
// References are Lifeprint (ASL University) pages by Dr. Bill Vicars, a Deaf
// ASL teacher. We link to them and do not copy their pictures or videos.
const page = (letter, name) => `https://www.lifeprint.com/asl101/pages-signs/${letter}/${name}.htm`;

// `shape` names a fingerspelling handshape the sign uses, shown as a drawing from
// web/handshapes/ (public domain, see the README there). It is set only where the
// source names that handshape and the drawing matches it; other signs get no picture.
// `cue` is a short reminder of how the sign is made, put in our own words from
// what that sign's Lifeprint page says in its text. A part is null where the
// page shows it only in pictures or video; the coach then points to the lesson
// instead of guessing. `also` links a Handspeak dictionary entry (Deaf-run) where
// its written description filled a part the Lifeprint text left out.
export const SIGNS = [
  { id: "who", shape: "L", gloss: "WHO", group: "Question words", url: page("w", "who"), cue: { hand: "L hand", where: "thumb tip on the chin", move: "bend and unbend the index finger twice" } },
  { id: "where", gloss: "WHERE", group: "Question words", url: page("w", "where"), cue: { hand: "index finger up (a 1 hand)", where: "in front of you", move: "wag it side to side from the wrist" } },
  { id: "why", shape: "Y", gloss: "WHY", group: "Question words", url: page("w", "why"), cue: { hand: "ends as a Y hand, palm toward you", where: "starts at the forehead", move: "pull forward and down while changing to the Y" } },
  { id: "yes", shape: "S", gloss: "YES", group: "Yes and no", url: page("y", "yes"), cue: { hand: "fist (S hand)", where: null, move: "nod the fist down twice at the wrist" }, also: "https://www.handspeak.com/word/2443/" },
  { id: "no", gloss: "NO", group: "Yes and no", url: page("n", "no"), cue: { hand: null, where: null, move: "two quick moves is polite, one is firm" } },
  { id: "not", gloss: "NOT", group: "Yes and no", url: page("n", "not"), cue: { hand: "A hand with the thumb out", where: "thumb under the chin", move: "flick it forward a few inches" } },
  { id: "hesheit", gloss: "HE / SHE / IT", group: "People and things", url: page("h", "he"), cue: { hand: null, where: "toward the person or thing", move: "point at who or what you mean" } },
  { id: "minemy", gloss: "MY / MINE", group: "People and things", url: page("m", "my"), cue: { hand: "flat hand", where: "chest", move: "rest it on the chest (pat twice for MINE)" } },
  { id: "that", shape: "Y", gloss: "THAT", group: "People and things", url: page("t", "that"), cue: { hand: "Y hand, palm down", where: "onto the flat palm of your other hand", move: "one move down" } },
  { id: "mom", gloss: "MOM", group: "People and things", url: page("m", "mom"), cue: { hand: "open 5 hand", where: "thumb tip on the chin", move: "touch, or tap twice" } },
  { id: "dad", gloss: "DAD", group: "People and things", url: page("d", "dad"), cue: { hand: "open 5 hand", where: "thumb tip on the forehead", move: "tap lightly" } },
  { id: "dog", gloss: "DOG", group: "People and things", url: page("d", "dog"), cue: { hand: "middle finger on the thumb, index finger out", where: null, move: "snap the middle finger off the thumb, twice" } },
  { id: "book", gloss: "BOOK", group: "People and things", url: page("b", "book"), cue: { hand: "both hands, flat", where: null, move: "open them, twice" } },
  { id: "water", shape: "W", gloss: "WATER", group: "People and things", url: page("w", "water"), cue: { hand: "W hand", where: "mouth", move: "tap the index finger on the mouth twice" } },
  { id: "home", gloss: "HOME", group: "People and things", url: page("h", "home"), cue: { hand: "fingertips and thumb together", where: "cheek, near the mouth", move: "touch, move toward the ear, touch again" } },
  { id: "like", gloss: "LIKE", group: "Actions", url: page("l", "like"), cue: { hand: "finger and thumb close into an 8 hand", where: "just out from the chest", move: "pull forward as they close" } },
  { id: "have", gloss: "HAVE", group: "Actions", url: page("h", "have"), cue: { hand: "both hands, bent", where: "upper chest", move: "bring them back to touch the chest" } },
  { id: "go", gloss: "GO", group: "Actions", url: page("g", "go"), cue: { hand: "both index fingers", where: "in front of you, hands apart", move: "throw them forward in a small arc, once" }, also: "https://www.handspeak.com/word/918/" },
  { id: "see", shape: "V", gloss: "SEE", group: "Actions", url: page("s", "see"), cue: { hand: "V hand, palm toward you", where: null, move: null } },
  { id: "drink", shape: "C", gloss: "DRINK", group: "Actions", url: page("d", "drink"), cue: { hand: "C hand", where: "mouth", move: "a short arc to the mouth" } },
  { id: "find", shape: "F", gloss: "FIND", group: "Actions", url: page("f", "find"), cue: { hand: "F hand (thumb and index finger touch), palm down", where: "in front of you", move: "lift it up a little" }, also: "https://www.handspeak.com/word/2746/" },
  { id: "hungry", shape: "C", gloss: "HUNGRY", group: "Feelings", url: page("h", "hungry"), cue: { hand: "C hand", where: "middle of the chest", move: "slide it down once" } },
  { id: "happy", gloss: "HAPPY", group: "Feelings", url: page("h", "happy"), cue: { hand: "flat hand, palm toward you", where: "chest", move: "circle forward, down, back and up, repeated" } },
  { id: "sick", gloss: "SICK", group: "Feelings", url: page("s", "sick"), cue: { hand: "both hands open, middle finger bent", where: "forehead and stomach", move: "bring both hands in to touch" } },
  { id: "hello", shape: "B", gloss: "HELLO", group: "Greetings", url: page("h", "hello"), cue: { hand: "flat hand, palm facing out", where: "side of the forehead", move: "move it away from the head" }, also: "https://www.handspeak.com/word/1015/" },
];

export const MARKERS_URL = "https://www.lifeprint.com/asl101/pages-layout/nonmanualmarkers.htm";

// What the face does for each marker, as taught on the Lifeprint page above.
// No example sentences here on purpose: practice sentences only come from
// Deaf-led teaching material, each with its source.
export const FACE_MARKERS = [
  { id: "neutral", name: "Statement", face: "Relaxed brows, head still." },
  { id: "yes_no", name: "Yes/no question", face: "Brows raised." },
  { id: "wh", name: "Wh-question", face: "Brows furrowed." },
  { id: "negation", name: "Negation", face: "Head shakes side to side." },
];

// Signs whose hand close-up is left out of "How to sign it", because the flat
// stick drawing reads as a different handshape than the lesson describes or
// cannot be read at all. Remove an id here to show its close-up again.
export const NO_CLOSE_UP = new Set([
  "hungry", "home", "drink", "dog", "water", "like", // drawn as a different handshape
  "who", "why", "yes", "that", "book", "see", "sick", "no", // cannot be read
  "hello", "hesheit", // the lesson text names no handshape to check the drawing against
]);

export const SHAPE_NAMES = { B: "flat hand", C: "C hand", F: "F hand", L: "L hand", S: "S hand (fist)", V: "V hand", W: "W hand", Y: "Y hand" };
export const shapePicture = (sign) => (sign.shape ? { src: `handshapes/${sign.shape}.svg`, name: SHAPE_NAMES[sign.shape] } : null);

// Signs checked by a rule on the hand points instead of by the model (see point.js).
// They are not among the model's 25 signs and not in its accuracy figure.
export const RULE_SIGNS = [
  { id: "you", gloss: "YOU", group: "People", rule: true, url: "https://www.lifeprint.com/asl101/pages-layout/indexing.htm",
    also: "https://www.handspeak.com/word/2448/", cue: { hand: "index finger", where: null, move: "point at the person you are talking to (here, the camera)" } },
];
