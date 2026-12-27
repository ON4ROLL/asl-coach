// Practice sentences. Every one is quoted from a Lifeprint (ASL University)
// page by Dr. Bill Vicars, a Deaf ASL teacher, with a link to that page. None
// are made up. `reviewed` stays false until a Deaf signer or ASL teacher has
// checked the list.
//
// Each word of the gloss is either a sign the hand model knows (`sign` is its
// id in signs.js) or a sign the coach cannot check yet (no `sign`).
// The face marker follows the rule taught on Lifeprint's non-manual markers
// page: furrowed brows for who/where/why questions, raised brows for yes/no.
const page = (letter, name) => `https://www.lifeprint.com/asl101/pages-signs/${letter}/${name}.htm`;
const KNOWN = {
  HUNGRY: "hungry", SICK: "sick", HAPPY: "happy", HAVE: "have", LIKE: "like", GO: "go", HOME: "home",
  WATER: "water", FIND: "find", BOOK: "book", WHERE: "where", WHO: "who", WHY: "why", DOG: "dog",
};
// `extra` tags more words for one sentence only. YOU is checked by a pointing
// rule (point.js); it is switched on only where it has been tried on a live camera.
const sentence = (gloss, english, marker, source, extra = {}) => ({
  gloss,
  english, // null where the source gives no English
  marker,
  source,
  reviewed: false,
  words: gloss.replace(/[?,]/g, "").split(/\s+/).map((word) => ({ word, sign: extra[word] ?? KNOWN[word] ?? null })),
});

export const SENTENCES = [
  sentence("HUNGRY YOU?", "Are you hungry?", "yes_no", page("h", "hungry"), { YOU: "you" }),
  sentence("FEEL SICK YOU?", "Do you feel sick?", "yes_no", page("s", "sick")),
  sentence("YOU FEEL HAPPY?", "Do you feel happy?", "yes_no", page("h", "happy")),
  sentence("YOU HAVE SISTER?", "Do you have a sister?", "yes_no", page("h", "have")),
  sentence("YOU LIKE DRIVE?", "Do you like driving?", "yes_no", page("l", "like")),
  sentence("YOU WANT GO HOME NOW?", "Do you want to go home now?", "yes_no", page("h", "home")),
  sentence("SOME CAT LIKE WATER?", "Do some cats like water?", "yes_no", page("w", "water")),
  sentence("YOU HAVE DOG AND CAT YOU?", "Do you have a cat and a dog?", "yes_no", page("d", "dog")),
  sentence("YOU FIND YOUR ASL BOOK?", null, "yes_no", page("b", "book")),
  sentence("YOUR HOME, WHERE?", "Where is your home?", "wh", page("w", "where")),
  sentence("YOU WANT GO WHERE?", "Where do you want to go?", "wh", page("w", "where")),
  sentence("YOU WORK WHERE?", "Where do you work?", "wh", page("w", "where")),
  sentence("I/ME THIRSTY, WATER WHERE?", null, "wh", page("w", "water")),
  sentence("YOU LOVE WHO?", "Who do you love?", "wh", page("w", "who")),
  sentence("HEARING-AID, WHO HAVE?", "Who has a hearing aid?", "wh", page("w", "who")),
  sentence("YOU SAD WHY?", "Why are you sad?", "wh", page("w", "why")),
  sentence("YOU PRACTICE SIGN, WHY?", "Why do you practice signing?", "wh", page("w", "why")),
];
