# NeuralBody

What lies under the skin: soft tissue, muscles that bulge, ribs and lungs that breathe.

**Status: just started.** There is no code to run here yet. The list below is what is being built.

## What it will do

- [ ] Soft tissue that hangs, swings and settles, learned from an exact simulation by a small network
- [ ] Muscles that pull as hard as each joint needs, keep their volume and lift the skin above them
- [ ] Breathing: ribs that turn on their own joints, a diaphragm, lungs, and faster breaths after effort
- [ ] One effort value that also drives heartbeat, skin colour and sweat
- [ ] Training that runs on an ordinary computer; no graphics card needed

## The Neural series

Seven repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does |
| --- | --- |
| [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch |
| **NeuralBody** (you are here) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness |
| [NeuralMotion](https://github.com/DragonLord1998/NeuralMotion) | Turns text into animations that are cleaned, looped and ready to blend |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything |
| [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) | Puts all parts together in one app |

## Characters

The examples will use a free character that anyone may use and change. No other character data belongs in this repo.

## Will build on

[Z-Anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy) (CC BY-SA 4.0) and [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/desc.html) (CC BY 4.0) for the anatomy. Files made from them will keep those licences and credits.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
