"""
Create the example data in examples/data/.

    items.json     13 original grade 3 ELA multiple-choice items, with passages,
                   evidence statements, and option rationales
    students.json  40 simulated students and their responses

Everything here is made up for demonstration. The items were written for this
repository and are not from any operational test. Responses are simulated from
a two-parameter logistic (2PL) IRT model, so the generating abilities are known.
Each student has a grade 3 ability (Theta) and a correlated grade 4 ability
(Theta_G4) for the extrapolation analyses.

Run from the repository root:
    python examples/make_example_data.py
"""

import json
import math
import os
import random

OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
N_STUDENTS = 40
SEED = 2026
G3_G4_CORRELATION = 0.85
G4_MEAN_GROWTH = 0.4


# ---------------------------------------------------------------------------
# Passages
# ---------------------------------------------------------------------------

PASSAGES = {
    "P1": """The Kite Contest

Maya and her grandfather spent all Saturday building a kite for the town contest. They used thin sticks, bright red paper, and a long tail made from old ribbons. When they reached the field, Maya saw kites shaped like dragons and fish. Her plain red kite looked small next to them.

"Maybe we should go home," Maya whispered.

Grandpa smiled. "A kite does not need to be fancy. It needs to be strong."

When the whistle blew, a gust of wind swept across the field. Many of the fancy kites twisted and tumbled to the ground. Maya's kite climbed higher and higher, its ribbon tail dancing in the sky. Maya held the string tightly and laughed.

At the end of the day, the judges gave Maya a ribbon for the kite that flew the longest. Maya tied the ribbon to the kite's tail. "Now it is even stronger," she said.""",

    "P2": """How Beavers Build

Beavers are some of nature's best builders. They live near streams and ponds in many parts of North America.

A beaver has large front teeth that never stop growing. It uses these teeth to cut down small trees. Then it drags the branches into the water.

Beavers build dams by stacking branches, rocks, and mud across a stream. The dam slows the water and makes a deep pond. In the middle of the pond, beavers build a home called a lodge. The door of the lodge is underwater, so wolves and bears cannot get inside easily.

Beaver dams help other animals, too. Fish, frogs, and ducks live in the ponds that beavers make. That is why some scientists call beavers "ecosystem engineers.\"""",
}


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------
# Each option is (text, rationale). The first field after the options is the
# correct option. a and b are the 2PL discrimination and difficulty used to
# simulate responses, and lure gives the relative pull of each wrong option.

ITEMS = [
    # --- Passage 1, literary ---
    dict(item_id="101", stim_id="P1", claim=1, target=4, dok=2,
         prompt="What is the central message of the story?",
         options=[
             ("Something simple can be just as good as something fancy.",
              "This option is correct because Maya's plain kite outlasts the fancy kites, which shows that simple things can succeed."),
             ("Kites should always be shaped like animals.",
              "This option is incorrect because the animal-shaped kites fall, so the story does not support this idea."),
             ("It is important to win every contest.",
              "This option is incorrect because the story focuses on strength over appearance, not on winning."),
             ("Grandparents know the most about the weather.",
              "This option is incorrect because Grandpa's advice is about how the kite is built, not about the weather."),
         ],
         correct="A", a=1.3, b=0.2, lure=[0, 1, 3, 1],
         evidence="The student will determine the central message of a literary text using key details."),
    dict(item_id="102", stim_id="P1", claim=1, target=1, dok=2,
         prompt="How does Maya feel when she first arrives at the field?",
         options=[
             ("excited", "This option is incorrect because Maya whispers that they should go home, which does not show excitement."),
             ("unsure", "This option is correct because Maya compares her kite to the fancy ones and wants to go home."),
             ("angry", "This option is incorrect because nothing in the story shows Maya is angry."),
             ("sleepy", "This option is incorrect because the story gives no detail about Maya being tired."),
         ],
         correct="B", a=1.1, b=-0.6, lure=[3, 0, 1, 1],
         evidence="The student will make an inference about a character's feelings using details from the text."),
    dict(item_id="103", stim_id="P1", claim=1, target=5, dok=1,
         prompt='In the story, what does the word "tumbled" mean?',
         options=[
             ("flew up quickly", "This option is incorrect because the kites are falling to the ground, not rising."),
             ("fell over and over", "This option is correct because the fancy kites twisted and fell to the ground."),
             ("changed color", "This option is incorrect because the sentence describes movement, not color."),
             ("made a loud noise", "This option is incorrect because the sentence does not describe a sound."),
         ],
         correct="B", a=1.0, b=-0.9, lure=[3, 0, 1, 1],
         evidence="The student will determine the meaning of a word using context clues in a literary text."),
    dict(item_id="104", stim_id="P1", claim=1, target=1, dok=2,
         prompt="Why did Maya's kite fly the longest?",
         options=[
             ("It was the biggest kite.", "This option is incorrect because Maya's kite looked small next to the others."),
             ("It was shaped like a dragon.", "This option is incorrect because the dragon kites were the fancy ones, and Maya's kite was plain."),
             ("It was built to be strong.", "This option is correct because Grandpa says a kite needs to be strong, and Maya's kite stays up when the others fall."),
             ("Grandpa held the string.", "This option is incorrect because the story says Maya held the string."),
         ],
         correct="C", a=1.4, b=0.0, lure=[1, 2, 0, 2],
         evidence="The student will use key details to explain why an event in a story happens."),

    # --- Passage 2, informational ---
    dict(item_id="105", stim_id="P2", claim=1, target=9, dok=2,
         prompt="What is the main idea of the passage?",
         options=[
             ("Beavers have teeth that keep growing.", "This option is incorrect because it is one detail, not the main idea of the whole passage."),
             ("Beavers build dams and lodges that help them and other animals.", "This option is correct because most of the passage explains what beavers build and how it helps animals."),
             ("Wolves and bears hunt beavers.", "This option is incorrect because predators are mentioned only once as a detail."),
             ("Ponds are found in North America.", "This option is incorrect because it is a minor detail about where beavers live."),
         ],
         correct="B", a=1.5, b=0.5, lure=[3, 0, 1, 1],
         evidence="The student will determine the main idea of an informational text."),
    dict(item_id="106", stim_id="P2", claim=1, target=8, dok=1,
         prompt="Why is the door of the lodge underwater?",
         options=[
             ("to keep the lodge warm", "This option is incorrect because the passage does not connect the door to warmth."),
             ("so fish can swim inside", "This option is incorrect because the passage says fish live in the pond, not in the lodge."),
             ("to keep wolves and bears out", "This option is correct because the passage states that wolves and bears cannot get inside easily."),
             ("so the beaver can find food", "This option is incorrect because the passage does not say the door helps the beaver find food."),
         ],
         correct="C", a=1.0, b=-0.8, lure=[2, 1, 0, 2],
         evidence="The student will identify key details that answer a question about an informational text."),
    dict(item_id="107", stim_id="P2", claim=1, target=8, dok=2,
         prompt="What happens when beavers build a dam across a stream?",
         options=[
             ("The stream dries up.", "This option is incorrect because the dam makes a deep pond, not a dry stream."),
             ("The water slows and forms a deep pond.", "This option is correct because the passage says the dam slows the water and makes a deep pond."),
             ("The trees grow taller.", "This option is incorrect because the passage says beavers cut down trees."),
             ("The fish leave the stream.", "This option is incorrect because the passage says fish live in the ponds beavers make."),
         ],
         correct="B", a=1.2, b=-0.3, lure=[2, 0, 1, 2],
         evidence="The student will describe a cause and effect relationship in an informational text."),
    dict(item_id="108", stim_id="P2", claim=1, target=10, dok=3,
         prompt='Scientists call beavers "ecosystem engineers" because beavers',
         options=[
             ("change the land in ways that help many animals", "This option is correct because beaver dams create ponds where fish, frogs, and ducks live."),
             ("study other animals in the pond", "This option is incorrect because the passage does not say beavers study animals."),
             ("use tools made by people", "This option is incorrect because beavers use their teeth and natural materials."),
             ("build homes only for themselves", "This option is incorrect because the passage says beaver dams help other animals too."),
         ],
         correct="A", a=1.6, b=0.9, lure=[0, 2, 1, 3],
         evidence="The student will interpret the meaning of a phrase using information from an informational text."),

    # --- Writing ---
    dict(item_id="109", stim_id=None, claim=2, target=9, dok=1, claim2_category="Edit/Revise",
         prompt="Which sentence uses capital letters correctly?",
         options=[
             ("We visited the zoo on monday.", "This option is incorrect because the name of a day, Monday, needs a capital letter."),
             ("We visited the Zoo on Monday.", "This option is incorrect because zoo is a common noun and should not be capitalized."),
             ("We visited the zoo on Monday.", "This option is correct because it capitalizes the first word and the day of the week only."),
             ("we visited the zoo on Monday.", "This option is incorrect because the first word of a sentence needs a capital letter."),
         ],
         correct="C", a=1.1, b=-0.4, lure=[3, 2, 0, 1],
         evidence="The student will edit sentences for correct capitalization."),
    dict(item_id="110", stim_id=None, claim=2, target=8, dok=2, claim2_category="Edit/Revise",
         prompt='A student wrote: "Sam wanted to plant a garden. ____, he bought seeds at the store." Which word best completes the sentence?',
         options=[
             ("However", "This option is incorrect because however signals a contrast, and buying seeds follows from wanting a garden."),
             ("Instead", "This option is incorrect because instead suggests Sam did something other than what he wanted."),
             ("So", "This option is correct because so shows that buying seeds is a result of wanting to plant a garden."),
             ("Because", "This option is incorrect because because would make the second sentence incomplete."),
         ],
         correct="C", a=1.2, b=0.4, lure=[3, 2, 0, 2],
         evidence="The student will choose a transition word that shows the relationship between ideas."),
    dict(item_id="111", stim_id=None, claim=2, target=1, dok=2, claim2_category="Organization",
         prompt='A student wrote this paragraph: "Dogs make great pets. They are loyal and love to play. Dogs can also help keep their owners safe." Which sentence would be the best ending for the paragraph?',
         options=[
             ("For all of these reasons, a dog can be a wonderful pet.", "This option is correct because it sums up the reasons and connects back to the main idea."),
             ("Cats like to sleep in the sun.", "This option is incorrect because it changes the topic to cats."),
             ("My dog's name is Max.", "This option is incorrect because it adds a new detail instead of concluding."),
             ("Some dogs are brown.", "This option is incorrect because it is a detail that does not relate to why dogs are good pets."),
         ],
         correct="A", a=1.3, b=-0.2, lure=[0, 1, 3, 2],
         evidence="The student will choose a concluding sentence that supports the main idea of a paragraph."),

    # --- Research ---
    dict(item_id="112", stim_id=None, claim=4, target=3, dok=2,
         prompt="A student is writing a report about how frogs grow. Which source would be most helpful?",
         options=[
             ("a book called Life Cycle of a Frog", "This option is correct because it is an informational source about how frogs grow."),
             ("a poem about a pond at night", "This option is incorrect because a poem is not likely to give facts about frog growth."),
             ("a website that sells pet supplies", "This option is incorrect because a store website is not about how frogs grow."),
             ("a story about a talking frog prince", "This option is incorrect because a fairy tale is fiction, not a source of facts."),
         ],
         correct="A", a=1.0, b=-1.1, lure=[0, 1, 1, 3],
         evidence="The student will select the most relevant source for a research topic."),
    dict(item_id="113", stim_id=None, claim=4, target=3, dok=2,
         prompt="Which detail would best support the idea that recycling helps the Earth?",
         options=[
             ("Recycling bins come in many colors.", "This option is incorrect because the color of bins does not show how recycling helps the Earth."),
             ("Recycling paper saves trees from being cut down.", "This option is correct because it gives a reason recycling helps the Earth."),
             ("Some people forget to recycle.", "This option is incorrect because it does not explain a benefit of recycling."),
             ("The recycling truck comes on Tuesday.", "This option is incorrect because the pickup day does not support the idea."),
         ],
         correct="B", a=1.4, b=0.6, lure=[2, 0, 2, 2],
         evidence="The student will select evidence that supports a stated idea."),
]

# Administered order: item sets in the order a student sees them.
SETS = [["101", "102", "103", "104"], ["109"], ["112"],
        ["105", "106", "107", "108"], ["110"], ["111"], ["113"]]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_items():
    items = {}
    for it in ITEMS:
        names = "ABCD"
        items[it["item_id"]] = {
            "item_id": it["item_id"],
            "subject": "ELA",
            "grade": 3,
            "item_type": "MC",
            "claim": it["claim"],
            "claim2_category": it.get("claim2_category"),
            "target": it["target"],
            "dok": it["dok"],
            "evidence_statement": it["evidence"],
            "stim_id": it["stim_id"],
            "stim": PASSAGES.get(it["stim_id"]),
            "prompt": it["prompt"],
            "correct_option": it["correct"],
            "options": [{"name": names[i], "text": text,
                         "is_correct": names[i] == it["correct"],
                         "rationale": rat}
                        for i, (text, rat) in enumerate(it["options"])],
            "interpretations": {},
        }
    return items


def simulate_students(n=N_STUDENTS, seed=SEED):
    rng = random.Random(seed)
    by_id = {it["item_id"]: it for it in ITEMS}
    rho = G3_G4_CORRELATION
    students = {}
    for s in range(1, n + 1):
        theta = rng.gauss(0, 1)
        theta_g4 = G4_MEAN_GROWTH + rho * theta + math.sqrt(1 - rho ** 2) * rng.gauss(0, 1)
        groups = {}
        for g, set_ids in enumerate(SETS, start=1):
            entries = []
            for iid in set_ids:
                it = by_id[iid]
                p = 1 / (1 + math.exp(-it["a"] * (theta - it["b"])))
                if rng.random() < p:
                    resp = it["correct"]
                else:                                 # a wrong option, weighted by its lure
                    names = [c for c, w in zip("ABCD", it["lure"]) if w > 0]
                    weights = [w for w in it["lure"] if w > 0]
                    resp = rng.choices(names, weights=weights)[0]
                entries.append({"item_id": iid,
                                "student_response": resp,
                                "student_score": "Correct" if resp == it["correct"] else "Incorrect",
                                "claim_target": f"Claim {it['claim']}, Target {it['target']}"})
            groups[f"set{g}"] = {"stim_id": by_id[set_ids[0]]["stim_id"], "items": entries}
        students[f"S{s:02d}"] = {"Theta": round(theta, 4), "Theta_G4": round(theta_g4, 4),
                                 "item_groups": groups}
    return students


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    items = build_items()
    students = simulate_students()
    for name, obj in (("items.json", items), ("students.json", students)):
        path = os.path.join(OUT_DIR, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        print(f"saved {path}")
    scores = [sum(e["student_score"] == "Correct" for g in st["item_groups"].values()
                  for e in g["items"]) for st in students.values()]
    print(f"{len(items)} items, {len(students)} students, "
          f"mean number correct {sum(scores) / len(scores):.1f} of {len(items)}")


if __name__ == "__main__":
    main()
