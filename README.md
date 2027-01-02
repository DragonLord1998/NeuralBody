# NeuralBody

What lies under the skin: soft tissue, muscles that bulge, ribs and lungs that breathe.

**[Open the demo](https://dragonlord1998.github.io/NeuralBody/)**. Alex or Sam stands, jogs, squats or dances, and you decide how hard that is. Heart and breath get faster, the skin flushes and sweats; softness and muscles have a slider each, and **Stiff** shows the same movement without any of it. It runs in the browser and needs WebGPU: a current Chrome, Edge, Safari or Firefox; on an iPad or iPhone, system version 26 or later. Nothing is installed.

[![Alex walks and then does squats; beside it the heart beats faster and the breaths become deeper](docs/demo.gif)](https://dragonlord1998.github.io/NeuralBody/)

**[Push Alex with a cube](https://dragonlord1998.github.io/NeuralBody/push/)**: fly a cube into Alex, by finger or mouse. The flesh gives way, and 132 muscles bring Alex back to standing, with steps where they are needed: see [below](#pushed-by-a-cube). **Blocks** shows what Alex is made of inside, cut open wherever you like: see [below](#solid-blocks).

**[The slow simulation of the chest](https://dragonlord1998.github.io/NeuralBody/chest/)**: glass, arms, twist, run, hop and lean, to turn, slow down and stop; a second part shows belly, seat and thighs in a walk, a jog, a jump, a squat and sitting down: see [below](#the-slow-simulation-of-the-chest).

Give it a rigged character and how it moves. It works out how hard every joint has to turn, which muscles do that, how the skin rises above them, how the soft parts swing, how the body breathes, and where the skin flushes and sweats. Everything comes from formulas and published measurements. It needs no scan and no anatomy model.

```sh
pip install git+https://github.com/DragonLord1998/NeuralBody
python -m neuralbody.demo            # makes one web page and opens it; add your own .glb if you like
```

```python
import nce                           # neural-character-engine, comes along
from neuralbody.body import Body

character = nce.load("alex.glb")
body = Body(character)
body.step(turns, places, effort, dt)     # J x 3 x 3 and J x 3 in the room; {role: 0..1} from an engine, or None
body.offset                              # n x 3 metres, added to character.file_points before the bones move them
body.values                              # {"blood": -1..1, "sweat": 0..1, "wet": 0..1, "cold": 0..1}, one number for every point
body.wet("neck", 0.8)                    # water; or numbers of points
body.press(points, 20)                   # something presses with 20 kPa: the skin pales, and flushes again when you call it with 0
body.room["air"] = 8                     # degrees C
```

**Where it stands (30 December 2026):** works, online: soft tissue that gives way to arms, furniture and carried things, muscles, breath, heartbeat, blushing and sweat on a web page. Being prepared: a small network for flesh that tight clothes press. What is done, in progress and next: [Roadmap.md](Roadmap.md).

## Completed

- [x] **Muscles.** 66 muscles and heads on each side. Torques come from the movement and the weight of 17 parts (Newton and Euler). The floor carries the feet; whoever sits or lies is carried by what is under them, which is found from the movement alone. The muscles share the work with the least sum of squared effort, start faster than they stop, and hold a little against each other. Every muscle keeps its volume, so shorter is thicker. One that pulls gets rounder as well, even if it stays as long as it is: thicker in its middle, thinner at its ends, [as measured on people](#muscles-against-people). Fat above it spreads and hides the bulge. Tendons stand out at wrist, neck, back of the knee and heel. What is finer than the points of a skin, the groove between two muscles or the edge where meat goes over into its tendon, is a small picture that a page lays on the skin while somebody pulls.
- [x] **Breathing.** Twelve pairs of ribs on their own axes (pump handle above, bucket handle below), a diaphragm, a belly, two closed lungs. Work leaves an oxygen debt that is paid back while the breath calms down; neck and belly muscles help when it is hard.
- [x] **Circulation.** Heartbeat, two temperatures, blood in the skin of each region, pressed skin, cold, sweat that dries and runs down, water from outside.
- [x] **Soft tissue.** Points 11 mm apart on belly, chest, seat, thighs, upper arms and calves. Every point is a spring that is solved exactly, so nothing can run away, and a small network (24 numbers a point) corrects it from the last three moments of the point and its neighbours. Both learned from a slow, exact simulation, and both run without PyTorch, in Python or in the browser. Tensed muscles are firmer, and what lies above them moves less; fat and gland stay as soft as they are, so a chest does not get firm with the muscle under it. What lies in front of the ribs and the chest muscle counts as fat and gland, however deep it is: softer, slower, and it hangs by its own weight as far as a snug suit lets it. Where a suit goes straight across a fold, between the legs or between the breasts, the cloth is held as the fold behind it is.
- [x] **What soft parts touch**, on a web page: the own forearms, a box that is carried, furniture, walls and the floor; a cushion presses only lightly, as it gives way itself. Flesh gives way in front of them and rises beside them, so that the body takes as much room as before, and comes back within half a second: see [below](#what-soft-parts-touch).
- [x] **Soft tissue, muscles, breath and water on a web page**, in a worker, for any page that draws a character: see [below](#on-a-web-page).
- [x] **All of it on an ordinary processor**, with numpy and scipy. PyTorch is only needed for training.
- [x] Arms keep clear of the side of the chest while Alex walks and in the movements made for them (NeuralCharacterEngine, NeuralMotion)
- [x] **A body in solid blocks**, bone, muscle, fat, gland and ligaments, for a slow and exact simulation: see [below](#solid-blocks).
- [x] **That simulation for the chest**, on a [page of its own](https://dragonlord1998.github.io/NeuralBody/chest/): pressed against glass, squeezed by the arms, twisting, running, hopping and leaning: see [below](#the-slow-simulation-of-the-chest).
- [x] **Alex moves like that simulation**, on every page that draws them with `createFlesh`: two small networks that copy it move chest, belly, seat and thighs, driven by the bones and the muscles: see [below](#on-the-whole-alex).
- [x] **A body that stands by its muscles**, on a [page of its own](https://dragonlord1998.github.io/NeuralBody/push/): a cube pushes it, it sways, steps or falls: see [below](#pushed-by-a-cube).

Each part works alone:

```python
from neuralbody.muscles import Muscles            # m.step(turns, places, dt); m.active, m.torque, m.mesh(i)
from neuralbody.breathing import Chest            # Chest(c).set(cubic_metres); .ribs(), .lungs(), .diaphragm()
from neuralbody.breath import Breath              # Breath(weight).step(work, dt); .litres, .pace; needs NumPy only
from neuralbody.blood import Blood                # Blood(weight, height).step(work, dt).values, one number for each zone; needs NumPy only
from neuralbody.circulation import Circulation    # the same laws for every point: Circulation(c).step(work, dt).values
from neuralbody.tissue import Tissue              # Tissue(c, use=("belly", "thighs"), softer={"belly": 1.5}).step(matrices, dt)
```

Soft regions: belly, chest, seat, thighs, upper_arms, calves (these are the default), flanks, back, forearms. `softer` makes a region softer than usual (up to about 1.7 was trained); it then swings more and hangs a little lower.

## Planned

In progress:

- [ ] Push Alex: get up from the floor by muscles alone nearly every time (now 5 of 48 falls within 90 seconds), and stay up under harder shoves

- [x] The chest network feels forces: a strap, hands and clothes that press
- [ ] The networks that copy the slow simulation, for Sam too, and the lower one taught with forces

Next:

- [ ] Springs and network learned anew with the present Alex
- [ ] More points in the bust, for the edge of a tight neckline or a seam
- [ ] Smaller networks for slower devices

The full list, brought up to date with every change: [Roadmap.md](Roadmap.md).

## On a web page

```sh
python -m neuralbody prepare alex.glb --out alex.flesh       # about half a minute, 0.5 to 0.7 MB; ready for Alex and Sam in flesh/
```

```js
import { createFlesh } from 'https://dragonlord1998.github.io/NeuralBody/js/flesh.js';

const flesh = await createFlesh({ character: 'alex.flesh', points, normals, faces });   // the mesh as in the .glb, in metres
flesh.moment({ time, bones, air, values });   // some thirty times a second: seconds, 12 numbers for each bone, litres in the lungs, colour and sweat
const skin = flesh.at(time - 0.04);           // for each picture: { offset, normals, values }, or null as long as there is nothing yet
flesh.softness = 1.5;                     // 1 as this body is, 2 twice as soft, 0.5 half
flesh.muscles = 1.5;                      // they show as in life unless you say so; a number up to 2 for more or less, false for none
```

Flesh is carried by what somebody wears: a suit or sports underwear holds it back the more, the farther it swings. `createFlesh({ ..., carried: 0 })` takes that away, for flesh that nothing holds; standing still and small movements are the same with both.

`offset` is added to the points of the file before the bones move them. The work is done in a worker of its own, also when the page has another address than this repo. Between two moments the skin is blended, so ask for a time a little more than one moment back. A device that is too slow leaves the muscles out, and if that is not enough, the network too: then it goes on with the springs alone (`flesh.springs`). [When there is time again](#a-whole-moment-on-a-page) both come back. The other options are described at the top of [js/flesh.js](js/flesh.js): bones in another order (`names`), and a limit for bones that jump (`bears`).

The file belongs to one character as it is. It holds a sum of the points, and `createFlesh` says so when the two do not fit; colours, marks and normals may change. After a change to the points it has to be made again. So that nobody is without soft parts meanwhile, the new file can lie beside the old one: `alex.other.flesh` beside `alex.flesh`. A page asks for `alex.flesh` as always, and only if that is for another shape, it takes the other one. That is how it is just now: `alex.flesh` is for the Alex up to 31 December 2026, `alex.other.flesh` for the one after that, whose legs are fuller; each names its own file of networks, `alex.learned` and `alex.legs.learned`. A server that is busy (429, 5xx) or silent is asked again after 0.5, 1.5 and 4 seconds, for this file and for those of the worker; a file that is not there (404) is said at once. Without a worker, `js/skin.js` does the same step by step, and `js/tissue.js` the soft tissue alone. None of it needs anything installed; the costly loops are WebAssembly, put together in `js/fast.js`.

**Muscles** need no call of their own: `offset` holds flesh, breath and muscles together. `js/muscles.js` does what `muscles.py` does, exactly and at every moment: how hard each joint has to turn, how 66 muscles on each side share that, how thick they get, which tendons stand out. Somebody who stands relaxed looks as they were made, whatever leg they stand on; muscles begin to show beyond that. An engine that knows more can say so in `flesh.moment`: `effort` ({role: 0..1}, for a load that cannot be seen in the movement), `rests` (names of the parts that lie on something; without it that is found out), and `helps` (muscles that help to breathe, as `Life.tell()` gives them).

**The relief of muscles that pull** is for what draws the skin. Grooves are a centimetre wide, and the points of a skin lie two or three centimetres apart on an arm, so no point can show them. With the first pull `values` has `relief` once, and from then on `tense` for every picture, in the form [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) takes: `character.values(skin.values)` is all a page has to do.

- `relief`, `{ size, data, mirrored }`: `size` x `size` places over the texture coordinates of the character, four numbers with a sign each (127 is 1). The first three say which way the skin leans at full pull, along the axes of the file (1 is half a metre for each metre), the fourth how high it lies (1 is 4 mm). `mirrored`: the right side of the body has the texture of the left one, so the first number has to be turned round there.
- `tense`: how much of it shows, a number for every point of the character. `null`, once, when nobody pulls any more: then there is nothing to draw, and it costs nothing.

It grows with `flesh.muscles` up to 1.5 and stays there; beyond that skin looks lumpy. On a suit half of it shows, because firm cloth spans over grooves. On the belly there is no more than a soft line down the middle, the outer edges of the straight muscle and three faint lines across, alike on both sides. The lower half of the lower leg has none: there tendons lie side by side. Where a texture lays one piece of skin over another, only that is shown whose faces are drawn in their usual size (on Alex that takes it away at the inside of the thigh, at the top and just above the knee).

The [demo](demo/main.js) of this repo is a short example of all that, with movements of NeuralMotion and a drawing of NeuralShaders. Breath and heart there are a short form of `breath.py` and `blood.py` ([demo/life.js](demo/life.js)); sweat comes six times sooner than in life. `node tests/demo.mjs` opens it in a real browser.

### What soft parts touch

Nothing is felt until a page says what there is:

```js
flesh.furnish(rows, { floor: 0 });        // once, and when it changes. Each row: x, y, z of the middle, width, height, depth, turn; metres and radians
flesh.moment({ time, bones, air, values,
  arms: true,                             // the own arms, from above the elbow to the wrist
  holds: [{ matrix, box, soft }] });      // what is carried: 12 numbers from its own frame to the room; x, y, z of its middle, width, height, depth;
                                          // soft: 1 for a cushion, a pillow, a towel or clothes, 0 or nothing for what is hard
```

That is the form of `home.surfaces`, `home.walls` and `home.inHands` of [NeuralHome](https://github.com/DragonLord1998/NeuralHome). `js/contact.js` looks at every point of the soft layer: what is inside a thing goes out of it; the room this takes goes from point to point to where nothing presses, and there the skin rises. Then the skin itself is laid onto the thing. Both together go no further than 70 percent of the depth of the flesh there, and never more than 40 mm. What is deeper in a thing stays in it: there the movement has to keep away. Something soft presses by 10 mm at most, and the skin is not laid onto it: the rest is for the cushion to give way, and whoever draws it has to dent it. When the thing is gone, a tenth is left after 0.4 s, without swinging. While nobody moves, what is seen follows a little behind (0.07 s), so that nothing trembles where a point just touches or just does not; the more something moves, the closer it follows. The springs and the network know nothing of it and go on underneath.

How arms hang when somebody stands relaxed is known beforehand, and what they touch then does not count: that looks the same, with contact and without. A finger of whoever looks on (`flesh.press`) pales the skin and moves no flesh; leave `arms` out while a visitor leads the character by the hand.

### Water, breath and heartbeat

**Water** is told to `flesh.moment` whenever it changes, in the axes of the bones, in metres, litres a minute and degrees C:

```js
water = {
  streams: [{ from: [0, 2.1, 0], to: [0, 0, 0], radius: [0.05, 0.12], flow: 9, warmth: 38 }],    // a shower or a tap
  still: [{ outline: [[-0.3, -0.7], [0.3, -0.7], [0.3, 0.7], [-0.3, 0.7]], floor: 0.1, height: 0.45, warmth: 38 }],    // a bath
  rubs: [{ at: [0, 1.2, 0.1], reach: 0.1, dry: 1 }],                                             // a towel, 0 when it is soaked
};
```

What a stream hits first gets wet, not what is in its shade. Water runs down over the skin from point to point and drips where nothing lies lower; about 35 g/m² cling and dry within a third of an hour. Hot water makes the skin redder, cold water paler. It all comes back in `values`, and with water two more:

- `values.runs`, a number for every point like the others, 0 to 1: how much water runs over the skin there just now. 1 stands for 100 g a second or more for each metre of width. `wet` says that the skin is wet, `runs` that something moves on it; it is 0 a few seconds after the shower is turned off.
- `values.drips`, `[{ at, much }]`: the numbers of the points where water falls off, such as fingertips and elbows, and how many g a second. At most 20 places, the most first. The soles somebody stands on are left out.

What has not changed is not named. When the water is gone both come once more, all 0 and an empty list, and they come like that at the start too: so a page knows that nothing runs yet, and can let sweat stand in beads.

Sweat stays a value of its own and does not run here. With empty lists the water is turned off. This is the form in which [NeuralHome](https://github.com/DragonLord1998/NeuralHome) tells it.

**The breath** is one Python file with NumPy, for Pyodide or a server:

```python
from neuralbody.breath import Breath, Lungs
breath = Breath(weight=63)
breath.step(0.4, dt)                      # work: 0..1 of the most this body can do for minutes
breath.litres                             # `air` for the page, IN LITRES (breath.air is in cubic metres); breath.asleep, breath.much and breath.pace: see the class

lungs = Lungs(engine)                     # or: an engine of NeuralCharacterEngine breathes by it from now on
```

**Heartbeat, colour and sweat** come from the same effort as the breath, in one more file with NumPy:

```python
from neuralbody.blood import Life
life = Life(engine)                       # instead of Lungs(engine): whoever works hard breathes deeper, the heart beats faster, they flush, then sweat
message = life.tell()                     # {"air": litres, "beat": 65, "pulse": 0..1, "values": {"blood": [...], "sweat": [...], "wet": [...], "cold": [...]}}
life.room["air"] = 8                      # degrees C; also "wind" in m/s and "humid" 0..1
life.blood.wet("hand", 0.5)               # water on both hands; "hand_l" is one, "all" is a shower
life.blood.press("seat", 8)               # kPa, until it is called with 0
life.blood.pace = 6                       # sweat takes minutes in life; so it takes a sixth of the time
```

`Blood(weight, height).step(work, dt)` does it without an engine. Its numbers are for 37 zones (`ZONES`). Give them to `flesh.moment` as `values`, and `flesh.at` gives them back for every point of the character, in the form [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) takes: `if (skin.values) character.values(skin.values)`. They are there only when something has changed, at most ten times a second. `flesh.press({ at, size, kpa })` is a finger on the skin: a small spot pales, and the blood is back in about a second.

**`air` on the page is in litres**, 0 to about 3. `Life.tell()` gives litres; `Lungs.air` and `Breath.air` are cubic metres, use `.litres` instead. `createFlesh` refuses more than 10 litres, and warns in the console when three breaths in a row stay below a hundredth of a litre. No breath at all is fine.

Everything here is also at `https://dragonlord1998.github.io/NeuralBody/`, as it lies in this folder, a minute after every change. `browser.json` names what a page loads from there. [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) takes its parts that way.

### Pushed by a cube

[![Alex takes a step back as a blue cube pushes the chest; beside it the same moment with the muscles at work, bright where they pull hard](docs/push.webp)](https://dragonlord1998.github.io/NeuralBody/push/)

[push/](push) is a page where nothing is played back. How Alex stands, sways and steps comes out of forces:

- **The world** is [MuJoCo](https://github.com/google-deepmind/mujoco), 500 times a second: 17 parts with the weights this repo works out, joints that end where they end in people, the floor, and the cube. Nothing holds or pulls Alex from outside; a test checks that.
- **The muscles** are the 132 of `js/muscles.js`. A muscle pulls as hard as its size, its present length and its speed allow, and needs some hundredths of a second to come and go ([push/force.js](push/force.js)).
- **The brain** ([push/brain.js](push/brain.js)) feels the body 0.09 s late, as nerves are. 125 times a second it asks for the torques that keep the weight above the feet, within what the muscles have and the floor can carry. Where that is not enough, a foot goes to the place where the fall ends. Shoved over the foot that carries, the other leg crosses, round it and not through it. The plan knows that the gluteus medius that holds the pelvis on one leg turns the thigh as well, that a straight knee goes no further, and that muscles sometimes give less than was asked; what is missing for a while is asked for on top.
- **The flesh** under the cube gives way and pushes back as a spring of the depth and firmness there; the skin is dented by `js/contact.js` as everywhere else.

Sliders: 20 to 600 N, 8 to 40 cm, 1 to 40 kg. **Throw it** sends the cube off with the chosen force. **Muscles at work** shows every muscle, brighter the harder it pulls. **Blocks** shows the [solid blocks](#solid-blocks) instead of the skin. On a phone the sliders fold away, so that the picture has most of the screen.

Whoever is pushed too hard falls and stays down until **Start again**. With **Tries to get up** Alex rolls over, comes onto hands and knees, tucks the toes under, comes up onto both knees, puts one foot forward and stands up over it, all by the same muscles. After a failed try Alex lies still for a moment and tries again. **Most tries still fail**: of 48 real falls, 5 end in standing (for ten seconds at least) within 90 seconds. The weak spot is the last rise, over one foot that often lands on its toes and not flat. That is why it is off at first. The way up is drawn by `push/tools/way.mjs` and practised in parts with `push/tools/learn_up.mjs`; `push/tools/chain.mjs` counts who gets up.

`node tests/push.mjs` checks the body, `node tests/push_page.mjs phone,sideways,tablet,desk` the page.

| Pushed by a cube | Result |
| --- | --- |
| Weights and forces of all joints, against MuJoCo | 0.0001 kg m² and 0.001 N the largest differences |
| Standing for 4 s by muscles | sways 4.2 cm; the hardest muscle pulls with 20 % |
| 60 N for 0.2 s against chest and hips, each from 32 sides | 64 of 64 stay up for 5 s |
| 90 N, the same | 47 of 64; between 43 and 47 depending on what happened in that world before |
| 120 N, the same | 27 of 64 |
| Getting up after a fall, 48 falls, 90 s each | 5 stand for at least 10 s |
| A cube of 5 kg held against the chest with 40 N | the first touch reaches 127 N and goes 37 mm deep |
| Two seconds of that world on one core of a cloud computer | 0.40 s in the test, right after its start |

### Solid blocks

[![Alex in solid blocks, cut open through the left breast: a layer of fat, the gland, chest muscle, ribs, lungs, belly and thigh](docs/blocks.webp)](https://dragonlord1998.github.io/NeuralBody/push/)

A muscle as a line with a thickness can pull, and a number can say how deep the bone lies, but neither can be squashed against glass and bulge sideways. So [neuralbody/solid.py](neuralbody/solid.py) fills a character with some 250,000 tetrahedra without a gap: 7 mm long in the breasts, up to 26 mm elsewhere.

```sh
pip install "neuralbody[solid] @ git+https://github.com/DragonLord1998/NeuralBody"
python -m neuralbody solid alex.glb --out alex.blocks --mesh alex.npz     # about a minute. .npz: everything for a simulation; .msh: the same blocks for Gmsh and others
```

- **What each block is** comes from what this repo knows already: the bones and the rib cage of `shape.py` and `breathing.py`, the fat, and the 132 muscles, each with about the volume it has in the table and with the way its fibres run. Left to themselves muscles would fill all the room between fat and bone, much more than they measure; the room that is over is fat, near the skin first.
- **New is what a breast has of its own**: the gland, a quarter of it (measured on 80 women: 1 to 76 %, [21 % on average](https://pmc.ncbi.nlm.nih.gov/articles/PMC5052327)), and ligaments: strands from the chest muscle to the skin, and a ring round the foot that holds on to ribs, breastbone and collar bone. Ligaments are far thinner than a block, so they are cables that only pull, as in the model of [Mira et al. 2018](https://arxiv.org/abs/1811.10221). The skin is the outside of the blocks, a shell for a simulation.
- **How firm** each stuff is stands in `STUFF`, with its sources. For breasts published values lie [a hundredfold apart](https://pmc.ncbi.nlm.nih.gov/articles/PMC10106631/table/T1), so those are a start to be tuned by eye. A calf muscle gets [some 14 times firmer](https://pmc.ncbi.nlm.nih.gov/articles/PMC5769952) when it pulls; the blocks say which muscle they belong to, so that a simulation can do that.
- **On the page** the blocks are only looked at: they go with the bones and with the skin above them, and muscles light up as they pull. **Cut open** takes away all that lies to the left of the cut, and each stuff has a button of its own. The file (2 MB) is loaded when somebody asks for it.

What is simple about them: shoulder blades are missing, face, hands and feet are rough, organs are one stuff, and the shape is the one Alex has while gravity pulls. The simulation [below](#the-slow-simulation-of-the-chest) first finds out how the flesh would lie without it.

| Solid blocks of Alex | Result |
| --- | --- |
| Blocks, corners, ligament pieces | 250,285, 50,355, 748 |
| Gaps, blocks turned over | none, none |
| Skin of the blocks against the skin of Alex | half within 0.3 mm, 95 % within 1.2 mm, 5.7 mm at worst |
| Weight of all blocks, from what they are made of | 49.6 kg; Alex weighs 50.1 |
| Bone and ribs, muscle, fat, gland, organs | 7.7, 20.1, 15.8, 1.0, 5.1 kg |
| Share of each of the 132 muscles, against the table | half of them within 20 %; 2 % before the legs became fuller, as the muscles of the legs were stretched with them and the table was not. The test allows 15 % and fails here |
| A tenth of its own weight sideways on the breast (small movements only) | solved in seconds; it moves by 3.2 mm, its volume by 0.01 %, no block turns over |

`python tests/test_solid.py` prints these.

### The slow simulation of the chest

[![Alex's trunk with a checked pattern on the skin: pressed against glass, squeezed between two arms, in the air of a hop, leaning forward](docs/chest.webp)](https://dragonlord1998.github.io/NeuralBody/chest/)

[train/chest.py](train/chest.py) takes the 120,297 blocks of the trunk, holds bone and ribs, moves them, and lets everything else follow by its own weight and firmness. It is far too slow for a page (a second of movement takes 8 to 14), and exact enough to learn from. It runs on [libuipc](https://github.com/spiriMirror/libuipc) (Apache 2.0) and needs an NVIDIA card; the free Tesla T4 of Google Colab will do.

```sh
pip install pyuipc==1.0.1 pyvista imageio imageio-ffmpeg
python train/chest.py rest alex.npz rest.npz                         # alex.npz: from `python -m neuralbody solid`, see above
python train/chest.py move alex.npz rest.npz run.npz --what run      # press, arms, twist, run, hop, lean
python train/chest.py measure alex.npz rest.npz run.npz              # the figures below
```

- **First the shape without gravity.** The Alex we have already hangs. So the blocks are moved against what gravity does to them, again and again, until they sag into the Alex who stands there.
- **She hangs as the simulation left her.** Until 30 December 2026 her breasts stood higher than such flesh would. So it was made four times softer, with a weak skin, and allowed to sag: the tips came to rest 6 cm lower. That shape, and only the shape, is the new Alex ([train/reshape.py](train/reshape.py) puts it into every file that holds her); in the movements flesh and skin have their real firmness.
- **Fuller legs.** On 1 January 2027 the legs became fuller, after tailored pictures of Alex: the thigh from 13 to 16 cm wide and from 42 to 50 cm around, the calf from 30 to 37 cm around. [train/legs.py](train/legs.py) says by how much the skin goes out at every height and on each side; most of it is on the outside, so the thighs do not rub. The bones stay, and the muscles and the fat between bone and skin follow evenly. The networks for belly, seat and thighs were not trained again: they move the fuller thigh by as many millimetres as the thinner one, which is a little less than so much flesh would.
- **The skin** is a thin shell on the blocks. Breast skin is soft at first (15 to 20 kPa) and gets much firmer somewhere between 10 and 60 % of stretch ([measured on samples](https://pmc.ncbi.nlm.nih.gov/articles/PMC5582008)). Ours begins with 20 kPa. How fast it gets firmer is the one number that was chosen by the result: with skin that stiffens four times more slowly the tips travel 25 cm in the run.
- **Contact**: skin does not go through skin or glass, and rubs on it.
- **On the page** the movements are played back, as a mix of 48 shapes that were found in them ([chest/moves.js](chest/moves.js)). The slider shows how few of them would do. These six are the simulation itself; what the network makes of it stands [further down](#a-network-that-learns-from-it).

| The chest | Result |
| --- | --- |
| Shape without gravity, let sag again, against Alex as she stands | 0.03 mm off, 0.2 mm at worst |
| Run: 4 cm up and down, 2.7 times a second, no bra | the tips travel 20 cm beside the ribs. Published: [up to 20 cm for a D cup](https://pmc.ncbi.nlm.nih.gov/articles/PMC9237383), [6.7 cm](https://pmc.ncbi.nlm.nih.gov/articles/PMC7365429) for breasts of 0.7 litres on average; Alex has 1.9 a side |
| Hop: the same twice a second | 12 cm |
| Lean: 80 degrees forward | the tips go 26 mm forward and 40 mm towards the head, beside the ribs |
| Arms: two round sticks of 9 cm come 7 cm in from the sides, and go again | the tips are 0.5 mm from where they were |
| Stretch of the skin against the shape without gravity (19 of 20 places are below) | standing 14 %, run 42 %. [Measured on 39 women](https://pmc.ncbi.nlm.nih.gov/articles/PMC7365429): standing 31 % (14 to 74), running 46 % (25 to 93) |
| Pressed 6 cm into glass, and back | the tips are 0.8 mm from where they were a second later |
| Six movements as 48 shapes | 0.05 mm off, 1.6 mm at worst; 2.1 MB; about 4 ms a picture to mix on one core of a cloud computer |

What is not right yet: leaning forward the flesh hangs less than in the footage we compare with. How soon a swing dies down comes from the way time is cut into steps, not from a measurement. Ligaments push as well as pull. The arms are stiff sticks, and there are no clothes.

`node tests/chest_page.mjs` checks the page.

#### Belly, seat and thighs

[train/lower.py](train/lower.py) does the same with the piece from below the breasts to above the knees, 73,477 blocks. Here the bones move against each other: pelvis, spine and thigh bones go where the skeleton goes in a movement of NeuralMotion, and muscles, fat and skin follow. Muscles pull as hard as the movement needs. The page has it under "Belly, seat, thighs". The six seconds of sitting down took 78 on a Tesla T4 that was busy with another simulation as well.

```sh
PYTHONPATH=../NeuralCharacterEngine python train/lower.py bones ../NeuralCharacterEngine/examples/alex.glb ../NeuralMotion/motions alex.npz lower.moves.npz
python train/lower.py rest alex.npz rest.lower.npz
python train/lower.py move alex.npz rest.lower.npz lower.moves.npz squat squat.npz
python train/lower.py measure alex.npz rest.lower.npz squat.npz
```

How far a place on the skin goes at most from where the bones alone would have it, in mm. That is swinging and pressing together, and also the fold and the bulge of a bent hip:

| | Seat | Belly |
| --- | --- | --- |
| Walk | 16 | 18 |
| Jog | 23 | 39 |
| Jump | 22 | 59 |
| Squat | 65 | 66 |
| Sitting down on a hard seat | 45 | 64 |

Standing, gravity moves this flesh by 5 mm at most, so the shape of Alex is the same as before here. None of these figures has been held against a measurement yet. The five movements as 48 shapes are 0.31 mm off, 5.7 mm at worst (2 MB).

##### Muscles that pull

[train/tense.py](train/tense.py) makes the 59 muscles of this piece work. `neuralbody/muscles.py` says how hard each one pulls in every moment, and every block of it then pulls along its fibres with that stress, up to 60 N/cm². What relaxed standing needs is taken off, as Alex was made with it. libuipc has no such material, so [train/fibres.patch](train/fibres.patch) adds it to its CUDA code, and [tests/fibres_gpu.py](tests/fibres_gpu.py) holds it against a sum by hand: a free bar gets 0.9063 of its length, 0.9060 by hand.

- A fibre that is longer than the others of its row pulls harder, by the short-range stiffness of muscle ([Cui et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2488157/)). Otherwise muscles gather in lumps.
- No row gets shorter than its muscle's line says, or than the bones would have it if they are closer. Otherwise the buttock gets a point.
- Tendons are no blocks. The ends of the meat are drawn to where the line has them, no harder than the muscle itself pulls.
- Muscles behind a deeply bent hip keep a lever, and the feet also press sideways on the floor. Without both the big buttock muscle would need all its strength for a squat without weights; so it peaks at 44 %. The lever is our own estimate. Both are in `neuralbody/muscles.py`, `neuralbody/dynamics.py` and `js/muscles.js`, so the muscles of every page work that way too.

Against muscles that never pull (`slack` at the end of the command) the skin is elsewhere by, in mm:

| | On average (rms) | At most |
| --- | --- | --- |
| Walk | 2.5 | 15 |
| Jog | 4.8 | 24 |
| Jump | 3.8 | 32 |
| Squat | 3.2 | 19 |
| Sitting down | 3.7 | 37 |

What is missing: how fast a fibre gets shorter does not change its pull, feathered muscles pull as if their fibres ran along the muscle, and muscles cannot slide past each other. Blocks that lie far from the line of their muscle stay slack.

#### A network that learns from it

The page has both under "Learned", with the simulation beside them: one network for the chest, one for belly, seat and thighs. A small network goes on from one 60th of a second to the next by itself. It knows how much of each of 48 shapes is there now and a moment ago, and how the bones under the flesh move; the one for belly, seat and thighs also knows how hard the muscles pull.

Movements that the networks never saw, from the first moment to the last without help, in mm of the skin (rms):

| | Learned from | Numbers | The skin moves | Network off | Best linear rule off | Worst movement |
| --- | --- | --- | --- | --- | --- | --- |
| Chest | 62 movements | 73,000 | 11.4 | 0.39 | 3.8 | brisk walk: 0.70 of 15.3 |
| Belly, seat, thighs | 44 movements | 95,000 | 13.6 | 1.22 | 10.0 | shaking a pillow: 1.70 of 7.3 |

Those are 9 and 7 movements for the test. The figures include what a mix of so few shapes cannot show: 0.13 mm for the chest, 0.80 for belly, seat and thighs, where more shapes would help. A step takes 0.1 to 0.2 ms in JavaScript on one core of a cloud computer; no phone has been timed yet. On the page the chest starts without knowing how fast it was, which costs up to 0.25 mm on average over a movement.

The chest network also feels forces, at 32 places of the skin. So it needs to know nothing about a strap, a hand or a dress: whoever can say how hard something presses where moves the flesh. [train/forces.py](train/forces.py) makes what it learned that from, random pushes, drags and a strap in the slow simulation. It has 126,400 numbers and learned from 130 movements, 18 minutes in all, for 25 minutes on an L4. What it never saw, in mm (rms):

| | The skin moves | Network off |
| --- | --- | --- |
| Nine movements without a force, as above | | 0.14 to 0.70 |
| A strap that is pulled | 8.8 | 0.83 |
| Six rounds of hard random pushes | up to 17.6 | 0.62 to 7.33 |
| Everything together | 14.0 | 2.37 (best linear rule 6.13) |

So calm pushes come out well, and the hardest ones can be off by a good third. On the page the strap can be dragged with a finger.

**The last test: a real dancer.** 30 seconds of dancing were [captured from a video](https://github.com/DragonLord1998/NeuralMotion/blob/main/docs/capture.md) and fitted to Alex. The slow simulation did them as well, only to compare; the networks were not taught with them. On their own from the first step to the last, in mm of the skin (rms):

| | The skin moves | Network off | Worst moment | The shapes alone |
| --- | --- | --- | --- | --- |
| Chest | 7.3 | 0.53 | 2.5, 9.0 s in | 0.06 |
| Belly, seat, thighs | 8.2 | 3.24 | 8.8, 12.7 s in | 1.46 |

The chest is 0.26 mm off in the middle moment and worst in two quick spins: the dancer turns at up to 8.9 radians a second. Before it was taught with forces it was 0.96 mm off, and 7.0 in the first spin: its movements then turned at 4.6 at most, those with forces at up to 9.7. Belly, seat and thighs are 2.5 mm off in the middle moment, and that all through the dance. In 71 % of its steps at least one input lies outside what the network was taught, most often how far a thigh is turned in or out (the one leg in 47 %, the other in 35 % of the steps). That is the likely cause, not a proven one. "Dance from a video" is in the demo, and on the page of the slow simulation under "Learned", with the simulation beside it.

What they cannot do: the lower network knows no forces, neither knows a glass or a chair, and they are as right as the simulation, which has not been held against a scan of a person. The muscle under the breasts is slack in the simulation of the chest.

[train/moves.py](train/moves.py) puts together 71 movements for the chest, 10 minutes in all: walks, jumps, bending down, lying down and others from NeuralMotion, and made-up ones that mix leaning, turning, bouncing and dead stops. Belly, seat and thighs have 51, 6 minutes. `follow` simulates them, and [train/learn.py](train/learn.py) teaches the network, 25 minutes for each on an A100.

```sh
PYTHONPATH=../NeuralCharacterEngine python train/moves.py ../NeuralCharacterEngine/examples/alex.glb ../NeuralMotion/motions moves.npz
python train/chest.py follow alex.npz rest.npz moves.npz clips/      # 3 hours on a Tesla T4; can be stopped and started at will
python train/learn.py clips/ moves.npz chest.net.npz --minutes 25
python train/learn.py clips/ moves.npz chest.net.npz --page chest/chest.net

python train/lower.py follow alex.npz rest.lower.npz lower.learn.npz clips.lower/
python train/learn.py clips.lower/ lower.learn.npz lower.net.npz --minutes 25
python train/learn.py clips.lower/ lower.learn.npz lower.net.npz --page chest/lower.net --blocks alex.npz
```

#### On the whole Alex

[train/onto.py](train/onto.py) lays the shapes of both networks onto the skin that every page draws: 3,500 points of the chest, 1,800 of belly, seat and thighs. The result, `flesh/alex.learned` (2.9 MB), is named in the prepared file, so a page asks for nothing new: `createFlesh` begins with the springs, and as soon as that file is there the networks come in over a second. [js/learned.js](js/learned.js) steps them 60 times a second, whatever the page does. At the knees, the arms and the back the springs go on from there, and at the waist one network goes over into the other.

Movements that the networks never saw, on the points of the skin that belong to them wholly, against the slow simulation, in mm (rms), 30 moments a second as on a page, bare:

| | The skin moves | Springs, as before | Networks |
| --- | --- | --- | --- |
| Chest: brisk walk | 18.5 | 16.0 | 1.4 |
| Chest: dance | 7.9 | 6.5 | 0.6 |
| Chest: a low drawer | 17.1 | 13.4 | 0.7 |
| Chest: shaking a pillow | 12.6 | 10.4 | 1.0 |
| Belly, seat, thighs: brisk walk | 10.7 | 10.4 | 2.8 |
| Belly, seat, thighs: dance | 8.5 | 8.3 | 1.8 |
| Belly, seat, thighs: a low drawer | 24.3 | 23.8 | 5.1 |
| Belly, seat, thighs: shaking a pillow | 8.5 | 8.3 | 2.3 |

Much of what the springs miss below the waist is not swinging but how flesh folds and stretches when a hip bends, which they never knew.

- **Muscles** drive the lower network, as `js/muscles.js` finds them in every moment. That they get thicker is in what it learned, so the swelling of `js/muscles.js` is left out there.
- **What somebody wears** (`carried`) holds the breasts back the more, the farther they swing, as before. The networks learned from bare flesh. Belly, seat and thighs are not held back by it.
- **Clothes** press on it: `flesh.wears(pressure)` takes how hard they press on every point, as `wardrobe.presses()` of NeuralCloth gives it, and the chest gives way and comes back. `flesh.felt` says at which points, so that the clothes dent the skin less there (`wardrobe.gives`). Below the waist clothes do not move the flesh yet.
- **What presses** (arms, hands, a seat, a box) dents the flesh by the same rule as before, on top of what the networks say. A push of 15 N in front moves the chest by up to 23 mm, and it comes back to within 0.2 mm.
- **Softness** makes the breasts swing and hang farther; below the waist only what is quicker than half a second, as a fold stays a fold.
- **Folds in the groin.** Where a hip bends deeply, the simulated skin buckles into folds finer than the triangles that are drawn, and that looked like a lump. `onto.py` evens the shapes out there, at 200 points. Without that the low drawer would be 1.3 mm off instead of 5.1, and the walk 2.4 instead of 2.8. Skin there also goes as far as the bones fold it, so which way it looks is worked out in the pose (`poses` in js/skin.js), or it would be lit inside out.
- **Touch** is a little rougher than with the springs, as the networks know none: a forearm in front of the chest stays 12.7 mm in the skin (11.8 with springs), whoever sits loses 50 cm³ of 44 litres (16 with springs; the test allows 28), and in a brisk walk the arms now press the swinging flesh by up to 5.8 mm. `tests/contact.mjs` runs on the springs.
- They are never told more than they were in training, nor go further, by more than 15 %.
- It costs 1.4 ms of a moment on a cloud computer, where springs, muscles and skin take 4.2. A device that is too slow goes back to the springs by itself, and `springs: true` never loads them.

Only the present Alex has such a file. Sam goes on with the springs, and so does `Body` in Python.

```sh
python -m neuralbody prepare alex.glb --out alex.flesh --strewn 0      # first; it does not know the networks
PYTHONPATH=../NeuralCharacterEngine python train/onto.py alex.glb alex.npz alex.flesh alex.learned chest.net.npz clips/ lower.net.npz clips.lower/
```

## Measured

On three bodies: Sam, a taller and heavier variant of Sam made by rule, and Alex, who has another build and another skeleton. `python tests/test_....py` prints these figures, `python tests/test_tissue.py browser` only those of tests with that name; `pytest tests` works too. On the laptop below `test_tissue.py` takes 8 to 10 minutes, 3 to 5 of them for `unseen`, the page 4 to 9, the others 1 to 3, depending on what else runs. What needs node says `skip` where there is none.

| What | Result |
| --- | --- |
| Joint torques against MuJoCo's inverse dynamics | 370 Nm the largest, 0.002 Nm the largest difference |
| Torque the muscles do not make (standing, squats, curls, twists, side bends, walking) | below 0.25 Nm in nine of ten moments, 0.4 Nm at worst; the squats need up to 131 Nm |
| Lever arms at rest | biceps 2.6 cm, up to 4.1 when bent; Achilles tendon 4.3; peroneus 3.0 (measured on specimens: 5.3 and 3.1); front of the knee 4.3 |
| Volume of a muscle over a whole curl | unchanged, while it gets 6 cm shorter |
| Muscles of somebody who sits, leans back or lies, the most tensed one of the seat, the back and the thighs | 2 to 5, 2 to 12 and 2 to 5 %; if only the feet carried, 100, 13 and 100 % |
| Who rests, found from the movement alone | in the 120 movements of NeuralMotion, on Alex and on Sam, the 31 that sit or lie, and none of the 89 others |
| Skin above muscles and tendons (squats, curls, twists, bends, walking) | 7.2 mm down to 14.1 mm up |
| Inside of an elbow bent by 100 degrees while the arm pulls | the skin moves by less than 1 mm there, by 9 mm on the upper arm: on the inside of a bent elbow or knee skin lies on skin, and nothing rises |
| Skin above muscles of somebody who stands relaxed | does not move at all; when an engine lets them shift their weight or look about, up to 0.7 mm on Alex, 0.4 mm on Sam |
| Contact: a flat thing 20 mm deep in the chest, the back or the seat of Alex | 0 to 1.4 mm of it are left on the back and the chest, 9 of 28 mm where somebody sits, as bone is near there; the skin beside it rises by 7 to 16 mm. Sam, with less flesh in front and points farther apart: 10 of 20 mm on the chest, 16 of 29 on the seat, below 1 mm on the back |
| Contact: a forearm 17 mm deep in the chest of Alex, 11 mm on Sam | 12 and 4 mm are left; nothing half a second after it is gone. On Alex, whose breasts hang lower since 31 December 2026, five places in the crease below them are left out: up to 28 mm there |
| Contact: volume | 100 to 550 cm³ move aside, and the whole body differs by 1 to 23 cm³ from the one without contact, 0.05 % at most |
| Contact: whoever keeps still | on a box, a wall, a seat or a bed the skin moves by less than 0.05 mm between two moments. Round folded arms the flesh finds its place within 0.8 s, and then moves by less than 0.2 mm |
| Contact: moments recorded in the flat of NeuralStudio, on the sofa, hugging a cushion there, on the side in bed | while nothing moves by more than half a millimetre, no place is more than 0.05 mm off the way of the moments before and after; over whole visits of eleven seconds 0.14 mm |
| Contact: the cushion that is hugged | presses Alex in by 8 mm and Sam by 10; a hard thing of that size, just as deep, by 39 |
| Contact: a box that is lifted past the body | up to 40 mm, for a third of a second, as the movement leads it that deep; 60 to 70 percent of the flesh there |
| Contact: somebody who stands relaxed or walks (the engine's walk) | every number the same as without it |
| Relief of muscles at full pull | grooves up to 2.1 mm deep, edges up to 2.1 mm high, the skin leans by up to 18 degrees; on the belly 1.3 mm at most. Left and right 0.1 mm apart at 95 of 100 places. Somebody who stands relaxed has none, at any number, and is drawn byte for byte the same |
| Air breathed in, against growth of the closed skin and of the lungs | 0.5, 1.5 and 2.6 litres: within 0.2 % on all three |
| Quiet breath | 15 a minute, 0.5 litres, diaphragm 13 to 24 mm, skin 6 to 8 mm |
| Breath at a fifth, half and all of the most a body can do for minutes | 22, 28 and 55 a minute of 1.0, 1.5 and 2.2 litres. How the air is shared between deeper and faster is our own choice |
| After fifteen minutes at 80 % | 40 breaths a minute of 2.1 litres, 17 of 0.6 two minutes later, calm again after five |
| Fifteen minutes at 80 % | 168 beats, core 37.9 °C, 0.35 litres of sweat an hour |
| Pressed skin is back after | 1.2 s, 2.4 s in the cold (measured on people: 1.0 to 1.2 s, 2.9 s) |
| Soft tissue, jumping, in a suit | up to 54 mm on Alex, 28 mm on the heavier Sam; 3 s after landing it moves by 0.02 mm a step at most |
| Jogging on the spot, Alex, in a suit | the foremost place of the chest swings up and down by 10 cm altogether; 18 cm before 29 December 2026 and with `carried: 0`. Measured on 23 women of sizes A to G at 10 km/h, at the nipple: 7.8 cm with no bra, 5.1 in an everyday bra, 4.0 in a sports bra ([Scurr et al. 2011](https://ojs.ub.uni-konstanz.de/cpa/article/view/4910/4553)). Alex is fuller than most of them |
| Volume of the whole body while soft parts swing (jumping) | within 0.6 % on both |
| Skin that turns over in a jump | none on either; on Alex 19 of 42,802 faces if the skin is not evened out |
| Standing still | the chest hangs 17 mm lower than on a firm body on Alex, 1 mm on Sam; a belly made 1.6 times softer 2 to 3 mm |
| Springs alone, against the network, standing | hang at the same place: up to 1.4 mm apart on Alex, 0.2 mm on Sam; blending from one to the other moves the skin by less than 0.1 mm a moment |
| Flesh above fully tensed muscles, while the body hops | moves 38 % less on Alex, 37 % on Sam; what is soft nearly down to the bone 6 and 2 % less, the front of the chest 6 and 7 %; somebody who stands relaxed hangs exactly as without |
| Python and browser version | the same to 0.01 mm; with the breath, from a prepared file, to 0.1 mm |
| Muscles on a page against Python: standing, squats, jumps, arms up, walking, sitting, lying | the skin within 0.1 mm at the very same moment, the tension within 0.1 %, the flesh with tensed muscles under it within 0.7 mm |
| Skin that turns over above flesh and muscles on a page | at most 8 of 42,960 faces on Alex, 0.01 % of the skin; none on Sam |
| Water on a page, under a shower | a step every tenth of a second at most: 8 ms of the processor on Alex, 4 to 5 on Sam, spread over four moments, up to 3 ms in one of them; nothing while nobody is wet |
| After a cut | the worker needs about 0.07 s until the flesh hangs still; the page shows the old skin meanwhile, and no picture is late |
| A web page in Chromium on the laptop below, with `createFlesh` and nothing drawn, while other work ran beside it | 60 pictures a second, 1 ms each on the page, ready after 0.6 s; the worker is timed [below](#a-whole-moment-on-a-page) |

### Muscles against people

A muscle is tensed as hard as it can while its joint stays where it is. How thick it is at rest and then was measured with ultrasound; the skin is what `muscles.py` makes of it, on Sam and on Alex. `python tests/test_muscles.py thick` prints it.

| | On people, mm | Skin above it, mm | Hollow round it, mm |
| --- | --- | --- | --- |
| Outer calf and the muscle below it | 15.2 to 22.0, 15.1 to 21.0 ([6 men](https://pmc.ncbi.nlm.nih.gov/articles/PMC2231202/)) | 5.6, 4.9 | 1.4, 1.1 |
| Inner calf | 17.1 to 16.9 (the same men) | gets thicker only as it gets shorter | |
| Front of the thigh | 28.8 to 33.9 ([15 men](https://doi.org/10.1186/2193-1801-2-548)) | 3.4, 3.3 | 0.6, 0.7 |
| Back of the thigh | 26.2 to 30.9 ([50 women](https://doi.org/10.3389/fphys.2024.1506553)) | 2.9, 3.0 | 0.3, 0.8 |
| Seat | 23.8 to 30.5 ([22 men](https://koreascience.kr/article/JAKO201718155358640.page)) | 5.1, 4.8 | 1.0, 1.0 |
| Biceps | 5.4 more ([13 women, 23 men](https://doi.org/10.14474/ptrs.2017.6.3.152)) | see the next row | |
| Round the upper arm, from hanging loosely to bent and tensed | 9 more in 175 women, 25 in 188 men; 16 and 35 in those who [play football for a living](https://doi.org/10.3390/sports12030069) | 12, 14 | |

Two thirds of it is there at a quarter of full pull, nine tenths at half (the same 15 men). So 1 for `flesh.muscles` is somebody who trains a little: at the arm more than the average woman, less than women who play football for a living, and well below the average man, on Sam too. Turn it up for a stronger body. Somebody who stands relaxed looks the same with any number, and the chest stays as soft. In a deep squat the front of the thigh hardly rises: its muscles are long there, and so thinner.

### Soft tissue against the slow simulation

Two movements the network did not learn from: jumping jacks, which are in no training clip, and running, quicker than in any of them. The error is the distance to the simulation as part of the movement of the soft skin (both root mean square; the skin moves by 3 to 4 mm on Sam and 14 to 16 mm on Alex). The simulation knows only the left half of a body. For the right side the whole body does the movement as in a mirror. The first number is the left side, the second the right one. Points 11 mm apart, which only Python uses:

| | Springs alone | With the network |
| --- | --- | --- |
| Sam, jumping jacks | 37 and 37 % | 27 and 28 % |
| Heavier Sam, running | 34 and 33 % | 24 and 24 % |
| Alex, jumping jacks | 60 and 56 % | 38 and 27 % |
| Alex, running | 64 and 61 % | 37 and 29 % |

Network and springs were taught with an Alex who looked another way until December 2026. Against the simulation of that one they were 22 and 26 % off in jumping jacks, the springs alone 42 and 44 %. The simulation of the present Alex moves the chest 12 % less, and nothing has learned that yet. The test allows the springs alone 55 %: at 11 mm they miss the present Alex by more, so this one check still looks at the simulation of the earlier one (44 to 51 %) until they are taught anew.

**On a page** points are 20 mm apart, and there much depends on how they happen to lie. `python train/strew.py alex_test_jacks` tries ten ways; `prepare --strewn 3` takes one of them. Jumping jacks:

| Points 20 mm apart | Springs alone | With the network |
| --- | --- | --- |
| Sam, as in `sam.flesh` (0), the best of ten | 40 and 41 % | 30 and 31 % |
| Sam, the worst of ten (1) | 42 and 43 % | 37 and 37 % |
| Alex, as in `alex.other.flesh` (3), the best of ten | 43 and 49 % | 34 and 33 % |
| Alex, as in that file before (1) | 36 and 45 % | 33 and 42 % |
| Alex, the middle ones of ten (6 and 8) | | 48 and 48, 37 and 48 % |
| Alex, the worst of ten (0) | 44 and 56 % | 48 and 65 % |
| The earlier Alex, as in `alex.flesh` (1) | | 47 and 33 % |
| The earlier Alex, the best and the worst of ten (4 and 2) | | 31 and 31, 28 and 63 % |

Running, the file of the present Alex is 32 and 33 % off with the network, 44 and 52 % with the springs alone. So with bad luck the network is worse than the springs on Alex; on Sam it was better in all five ways that were tried with both. A character that nobody has simulated gets the calmest of four ways, and nobody knows how lucky that is.

The springs alone hang where the network lets them hang. That is worked out, not learned: `follow` in `tissue.py` lets the network come to rest in six positions and pulls the springs so that they rest there too. It was measured on the earlier Alex: with points 20 mm apart it brings the springs nearer to the simulation, from 46 and 45 % on Sam and 46 and 46 % on Alex to 43 and 40, and 35 and 41 %. With points 11 mm apart it helps Sam (from 44 and 44 % to 38 and 36 %) but not Alex: 43 and 43 % became 42 and 44 %. There the network, or `Body(character, apart=0.020)`, is the better choice.

The widths over which the skin is evened out (20 mm where flesh is firm, 50 mm where it hangs) were chosen on these same clips, and on the walk and the jump below; the network itself has not seen them.

**A walk and a jump as NeuralCharacterEngine makes them**, on Alex, points 20 mm apart, thirty moments a second, against the same slow simulation. `bears` is the option that holds back hard pulls, for bones that jump from one moment to the next:

| | Simulation | As it is | `bears=8` | `bears=4` | `bears=2` |
| --- | --- | --- | --- | --- | --- |
| Farthest way in the jump | 118 mm | 114 mm | 114 mm | 110 mm | 93 mm |
| Error in the jump | | 32 % | 32 % | 35 % | 48 % |
| Error in the walk | | 28 % | 28 % | 28 % | 28 % |
| Quickest change of the skin in 1/30 s, at the landing | 86 mm | 84 mm | | | |
| A foot is set down 6 cm away within one moment: the leg quivers by | | 28 mm | 23 mm | 14 mm | 6 mm |

In that jump up to 38 of 42,447 faces turn over, a hundredth of a percent of the skin and most of it deep in creases; in the simulation it is 15. (This table and the two above it were measured before Alex's suit was changed on 28 December 2026: since then it goes straight across between the legs and between the breasts.)

The points are strewn at random. Before the skin was evened out, with seven nets of points (four 11 mm, three 20 mm apart) in all four cases, the network was between 23 and 37 % off and the springs between 38 and 49 %; the network was better on both sides every time.

**Time for one picture at 30 pictures a second** (two steps), in ms of one core of an Intel i3-8130U, a laptop processor of 2018. Quiet: little else was running. Busy: training and other work ran beside it.

| | Springs alone, quiet | With the network, quiet | With the network, busy |
| --- | --- | --- | --- |
| Soft tissue in the browser, points 11 mm apart | 6 | 13 | 41 |
| Soft tissue in the browser, points 20 mm apart | 3 | 5 | 20 |
| Soft tissue in Python, 11 mm | 5 | 11 | 25 |
| Soft tissue in Python, 20 mm | 1 | 3 | 9 |
| The whole `Body` in Python, 11 mm | | 17 | |
| The whole `Body` in Python, 20 mm | | 9 | |

The browser version was timed in Node.js, without drawing anything. The whole `Body` was measured on 28 December 2026 at the full 3.4 GHz, Alex walking and jumping, of every picture the quickest of 15 runs. That tensed muscles make the flesh firmer costs part of it: the version before took 13 and 7 ms in turns with this one.

Its loops have become leaner since, with the same skin to 0.0001 mm. Old against new in one go, with other work beside it, a moment of the prepared file (20 mm):

| | Old, middle and 95 of 100 below | New |
| --- | --- | --- |
| Alex with the network, one plain run | 11.9, 12.8 | 7.0, 8.0 |
| the same, of each moment the quickest of three runs | 11.0, 11.8 | 6.0, 7.0 |
| Alex with springs alone, one plain run | 6.9, 7.0 | 3.0, 3.0 |
| the same, of each moment the quickest of three runs | 6.0, 7.0 | 2.8, 3.0 |

The file for a page has its points 20 mm apart (`--apart` changes that). They are strewn at random, and with gaps as wide as that it depends on them how soon flesh comes to rest, so `prepare` tries up to four ways and takes the first calm one: 0.03 mm from picture to picture three seconds after a shaking on Alex, where others leave up to 0.4. How near it comes to the simulation depends on it, too: [see above](#soft-tissue-against-the-slow-simulation). So wide apart in Python it is `Body(character, apart=0.020)`. `network=False` leaves the network out. Building a `Body` takes about 5 s.

### A whole moment on a page

Thirty a second: flesh, breath, muscles and colour of the prepared file, in ms on the same laptop. First the middle one, then what 95 of 100 stay below. In Node.js, 150 moments of squats, jumps and lifting the arms:

| | Alex | Sam |
| --- | --- | --- |
| One plain run, time of the processor | 5.2, 7.9 | 4.5, 10.1 |
| Three runs, of each moment the quickest | 5.0, 5.9 | 4.2, 4.9 |
| One plain run, by the clock | 5.3, 8.1 | 4.7, 10.2 |
| The same while other programs took turns on the same core (an earlier version) | 21.4, 35.9 | 16.8, 27.1 |

The first three rows are from a processor that was cool and had little else to do. With other work beside it, it took about twice as long. When it gets too hot, its clock falls to as little as an eighth.

In Chromium, one plain run of eight seconds of jumps on Alex, by the clock, with a lot of other work beside it:

| | A moment |
| --- | --- |
| With muscles | 12.2, 15.6 |
| Without muscles | 8.8, 11.4 |
| With muscles and a shower | 14.4, 20.0 |

What soft parts touch costs 0.15 ms of each moment as long as nothing is near, 0.4 ms with a box held to the chest, 0.7 to 0.8 ms on a seat, and 0.8 to 0.9 ms with both at once (95 of 100 moments below 1.0): in turns with and without it, of each moment the quickest of eight runs, at 3.3 to 3.4 GHz.

That is time of the worker. The page itself only mixes the two newest skins, for every picture it draws: `flesh.at` takes 0.1 to 0.15 ms of its thread for the 24,201 points of Alex, where a plain loop took 0.5 (middle one of 600 pictures in Node.js, in turns). While the skin comes in during the first 1.2 s, or in a browser that cannot do four numbers at once, it is the plain loop.

The tests ask for 14 ms in the second row of the first table, as long as the processor runs at full pace; one that is too hot slows down, and then they say so and do not judge. By the clock a laptop as busy as this one does not keep to that. What somebody sees then is skin that comes a moment later; pictures do not wait for it.

**When there is too little time** (`js/pace.js`): if the middle one of thirty moments takes more than 18 ms four times in a row, about four seconds, the muscles are left out, and if that is not enough, the network. The first four seconds do not count, as a page that is still loading makes everything slow. Both come back when there has been time for them for ten seconds, and each time that was wrong it takes twice as long until the next try. Whatever goes or comes is blended over a second or more. `flesh.muscles` and `flesh.springs` say how it is just now; `flesh.muscles = true` tries everything again at once.

## Training

The slow simulation (`train/simulate.py`) cuts the flesh between skin and bone into tetrahedra of a rubbery, nearly incompressible material and solves them implicitly, 120 steps a second, with a thin firm skin on top. It makes clips of squats, jumps, runs and random movement on Sam, a heavier Sam and Alex. The springs and the network (`train/train.py`) learn from them.

```sh
pip install torch
python train/simulate.py clips/ --minutes 60               # goes on where it stopped; 27 clips, 1 to 8 minutes each
python train/train.py clips/ --minutes 14                  # repeat as often as you like, the state is saved every minute
python train/train.py clips/ --minutes 120 --whole 240 --state clips/long.pt    # a longer training
cp clips/tissue.npz clips/springs.npz neuralbody/
python tests/test_tissue.py                                # is it better than the springs on both sides?
```

The network in this repo comes from 84 minutes of training, the springs alone from the state after 48 minutes, on one or two cores of the laptop above. They learned from 20 clips, 12 of Sam and the heavier Sam and 8 of Alex; four more were kept for testing. All movements are made by rules.

## Not there yet

- The older network, which moves Sam, the arms, calves and back, is still a quarter to two fifths of the movement away from its simulation. It learned from an earlier Alex, and on the present one it depends on luck: strewn badly, one side of the chest is 65 % off, more than with springs alone. The file here is strewn well (34 and 33 %).
- The springs alone, for slow devices, are 43 and 49 % off on the present Alex, and with points 11 mm apart, in Python, 56 to 64 %.
- The volume of the body is not kept exactly while soft parts swing: up to 1.0 % off in the jumping test on Alex (the simulation itself: up to 0.4 %, in jumping jacks and running). The test allows 1.5 %.
- Contact is made by rule: the simulations that the networks learned from know none. Soft parts do not touch each other, and deep folds of the belly are only roughly right.
- An upper arm that goes ahead close to the body still goes into the side of the chest: over the ribs flesh is thin and gives way by 2 cm at most. In a walk, a squat and sitting down on Alex up to 4 to 5 cm of the arm stay inside. The movement has to be changed for that: in those pictures the upper arm would have to stand out by 25 degrees instead of 6 to 11.
- Hands are felt as a few round bars for the palm and the fingers, and only near soft parts. Things are boxes: a cup is felt as the box round it. What is longer than 90 cm in somebody's hands, a broom or a vacuum cleaner, is left out, as its box would be mostly air.
- Seats, sofa and mattress count as firm. NeuralHome lets them sink in under somebody while they are drawn, by its own rule, so a small gap can show between a mattress and the body.
- NeuralHome puts the lowest point of the hips on top of a seat, so a seat presses in by about 8 mm, less than in life.
- Only the feet carry weight. Somebody who sits, lies or leans needs torques from an engine (`body.step(..., torque=...)`).
- What somebody rests on is guessed: broad things under the hips, thighs, back, head and arms that lie low or lean back. Elbows on a table or a hand on a rail are not noticed; `rests=` tells it which parts lie on something.
- Hard landings ask for more than the knee muscles have; they are then all tensed, and the rest is missing.
- Turning the forearm, moving the shoulder blade, fingers and face have no muscles.
- Values are worked out for all points, also below painted clothes. Clothes do not keep heat or soak up sweat.
- The breath is drawn on the skin of the trunk only; the spine does not stretch.
- How thick muscles get was measured, how much of it arrives at the skin hardly: only [round the upper arm](#muscles-against-people) we found figures. That a layer of fat blurs what moves below it over its own thickness is our estimate. On Sam the points of a thigh lie up to 26 mm apart, so there the edge of a muscle can be no sharper than that, but for its relief.
- How deep the relief is, that a suit shows half of it, and all of the lines of the belly are our own choice, by eye. Nothing of it was measured on people.
- How much firmer a tensed muscle is (2.2 times at most) is our own estimate, and the slow simulation knows nothing of it: the springs and the network are only told that the place is firmer. The demo page plays back what Python worked out.
- Water on a page wets, warms and cools the skin, not the body: nobody shivers in a cold shower. Every point goes with one bone there, so near a bent joint water may be a centimetre off. Hair does not hold any.
- The dome of the diaphragm goes farther down in a full breath (40 to 72 mm for 1.5 litres) than most measurements on people.

## The Neural series

Seven repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does | Demo |
| --- | --- | --- |
| [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch | [open](https://dragonlord1998.github.io/NeuralCharacterEngine/) |
| **NeuralBody** (you are here) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin | [open](https://dragonlord1998.github.io/NeuralBody/) |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness | [open](https://dragonlord1998.github.io/NeuralShaders/) |
| [NeuralMotion](https://github.com/DragonLord1998/NeuralMotion) | Turns text into animations that are cleaned, looped and ready to blend | [open](https://dragonlord1998.github.io/NeuralMotion/) |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic | [open](https://dragonlord1998.github.io/NeuralCloth/) |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything | [open](https://dragonlord1998.github.io/NeuralHome/) |
| [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) | Puts all parts together in one app | [open](https://dragonlord1998.github.io/NeuralStudio/) |

## Characters

Both come with [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) and wear a short suit:

- **Alex**, by DragonLord1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The head is based on [GNM](https://github.com/google/GNM) by Google (Apache 2.0). The demo shows Alex.
- **Sam**, made from the body data of [MakeHuman](http://www.makehumancommunity.org) (CC0).

`flesh/alex.flesh`, `flesh/alex.other.flesh` and `flesh/sam.flesh` are worked out from them and have the same licences. The soft-tissue network learned from simulated movements of both. No other character data belongs in this repo.

## Built on

Code: [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD), [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) (Apache 2.0, with [MuJoCo](https://github.com/google-deepmind/mujoco), Apache 2.0, which also checks the torques in the tests), [PyTorch](https://pytorch.org) (BSD) for training. MuJoCo itself, 4.2.0 as its makers build it for browsers, lies in [push/lib](push/lib) for the page with the cube; no other code, model or mesh of others is copied here; all shapes under the skin are made by formula.

Facts and figures:

- Legs: pull, fibres and angles from the model of [Rajagopal et al. 2016](https://doi.org/10.1109/TBME.2016.2586891). Arms: volumes and cross-sections of [Holzbaur et al. 2007](https://doi.org/10.1016/j.jbiomech.2006.11.011). Trunk: lumbar model of M. Christophy, UC Berkeley 2010. Neck: [Roos et al. 2020](https://doi.org/10.1371/journal.pone.0219954). Ankle levers to compare with: [McCullough et al. 2011](https://doi.org/10.3113/fai.2011.0300)
- Thickness of tensed muscles and girth of the arm: see [the table](#muscles-against-people)
- Ribs: [Luu et al. 2021](https://doi.org/10.1152/japplphysiol.01046.2020), pump and bucket handle in quiet and full breaths
- Sweat of each region: [Taylor and Machado-Moreira 2013](https://doi.org/10.1186/2046-7648-2-4). Highest heartbeat for an age: [Tanaka et al. 2001](https://doi.org/10.1016/s0735-1097(00)01054-8), and how it calms down: [Wang et al. 2006](https://doi.org/10.1109/iembs.2006.259568). Pressed skin: [Schriger and Baraff 1988](https://doi.org/10.1016/s0196-0644(88)80675-9). Warmth: the two-node model of Gagge, Fobelets and Berglund 1986
- Fat from height and weight: [Deurenberg et al. 1991](https://doi.org/10.1079/bjn19910073). Heat of tensed muscle: [Umberger et al. 2003](https://doi.org/10.1080/1025584031000091678)

For the page with the cube: how hip muscles keep their lever when the hip is bent is our own estimate, made so that a bent hip is stronger than a straight one, as [measured on people](https://pure.psu.edu/en/publications/joint-moment-angle-properties-of-the-hip-abductors-and-hip-extens/).

Where the muscles run, how firm flesh is, how fat is spread and how strongly each place flushes are our own estimates. That goes for the chest too: 500 Pa (shear modulus) in front of the chest muscle is our choice, because published values lie far apart.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
