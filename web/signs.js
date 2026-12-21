// The 25 signs the coach knows, with a teaching reference for each.
// References are Lifeprint (ASL University) pages by Dr. Bill Vicars, a Deaf
// ASL teacher. We link to them and do not copy their pictures or videos.
const page = (letter, name) => `https://www.lifeprint.com/asl101/pages-signs/${letter}/${name}.htm`;

export const SIGNS = [
  { id: "who", gloss: "WHO", group: "Question words", url: page("w", "who") },
  { id: "where", gloss: "WHERE", group: "Question words", url: page("w", "where") },
  { id: "why", gloss: "WHY", group: "Question words", url: page("w", "why") },
  { id: "yes", gloss: "YES", group: "Yes and no", url: page("y", "yes") },
  { id: "no", gloss: "NO", group: "Yes and no", url: page("n", "no") },
  { id: "not", gloss: "NOT", group: "Yes and no", url: page("n", "not") },
  { id: "hesheit", gloss: "HE / SHE / IT", group: "People and things", url: page("h", "he") },
  { id: "minemy", gloss: "MY / MINE", group: "People and things", url: page("m", "my") },
  { id: "that", gloss: "THAT", group: "People and things", url: page("t", "that") },
  { id: "mom", gloss: "MOM", group: "People and things", url: page("m", "mom") },
  { id: "dad", gloss: "DAD", group: "People and things", url: page("d", "dad") },
  { id: "dog", gloss: "DOG", group: "People and things", url: page("d", "dog") },
  { id: "book", gloss: "BOOK", group: "People and things", url: page("b", "book") },
  { id: "water", gloss: "WATER", group: "People and things", url: page("w", "water") },
  { id: "home", gloss: "HOME", group: "People and things", url: page("h", "home") },
  { id: "like", gloss: "LIKE", group: "Actions", url: page("l", "like") },
  { id: "have", gloss: "HAVE", group: "Actions", url: page("h", "have") },
  { id: "go", gloss: "GO", group: "Actions", url: page("g", "go") },
  { id: "see", gloss: "SEE", group: "Actions", url: page("s", "see") },
  { id: "drink", gloss: "DRINK", group: "Actions", url: page("d", "drink") },
  { id: "find", gloss: "FIND", group: "Actions", url: page("f", "find") },
  { id: "hungry", gloss: "HUNGRY", group: "Feelings", url: page("h", "hungry") },
  { id: "happy", gloss: "HAPPY", group: "Feelings", url: page("h", "happy") },
  { id: "sick", gloss: "SICK", group: "Feelings", url: page("s", "sick") },
  { id: "hello", gloss: "HELLO", group: "Greetings", url: page("h", "hello") },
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
