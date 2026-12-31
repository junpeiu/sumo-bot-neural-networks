# Sumo Bot Neural Networks design system

All tokens are defined once at the top of `src/styles/base.css`. Nothing else in the site sets a raw font size, weight or radius.

## Type

Six sizes in total. Three do most of the work; three support them.

| Token | Size | Used for |
|---|---|---|
| `--fs-display` | 36 to 56px (fluid) | Page titles (`h1`) |
| `--fs-title` | 28px | Section titles (`h2`), large numbers |
| `--fs-body` | 16px | Paragraphs |
| `--fs-heading` | 20px | Card titles (`h3`), lead paragraphs, names in ranked lists |
| `--fs-small` | 14px | Navigation, buttons, tables, secondary text |
| `--fs-micro` | 12px | Data labels, captions, text drawn inside the network diagram |

- Three families: Bricolage Grotesque (self-hosted, `src/fonts/`) for headings and the brand, the system sans for text and tables, the system mono for live readings and data labels.
- Three weights: 400 text, 500 interface, 600 headings.
- Three line heights: 1.06 display, 1.2 titles, 1.6 body (1.5 for lead paragraphs).

## Space, shape, colour

- Spacing: a 4px-based scale, `--s1` (4px) to `--s9` (96px).
- Radius: panels and cards 14px, buttons and chips fully round, small cells 8px.
- One dark theme. One interface accent (`--accent`, orange). Blue (`--cool`) appears only as the negative value in data: losses, negative activations.
- Each bot has its own colour from `data/entrants.json`; it marks that bot's robot, its dot, network glyph, share bar and chips, never interface controls or border stripes.

## Texture and depth

Used sparingly. Each texture appears in one place and has a reason.

| Texture | Where | Why |
|---|---|---|
| Fine grain | One fixed layer over the whole page | Stops large dark areas looking flat or banded |
| Blueprint grid | Behind the network diagrams | Marks them as technical drawings of the brain |
| Pen and ink | The footer drawing (`src/ui/ink.ts`) and everyone's record on Drive (`src/ui/shove-ink.ts`) | The hand-made things on the site: a field sketch of the moment a match is decided, and the same shove again after a visitor's own match |
| Heat colours | The head-to-head grid | Orange to blue shows who came out ahead; this is data, not decoration |
| Soft shadows | Panels, cards, tables | Lifts surfaces off the background |

## Motion

- The landing page plays one pre-rendered film in a loop behind the text (`src/pages/home-film.ts`): four real matches from the tournament with moving cameras, the same on every visit. Chapters that hold a text panel dim it. Text fades in once per section.
- The film's readouts (sensor bars, network diagram, match clock) use readings recorded frame by frame while it was rendered, so they always match the picture.
- Everything honours "reduce motion": the film shows its still frame instead of playing, and reveals are instant.

## 3D

The world is an island at dusk with the ring on top, built from photographed material (`world-photo.ts`, files in `data/world/`). The sky and ambient light are an HDR photograph of a real dusk sky, shown darker so the site stays dark. Trees, rocks, ferns and lanterns are 3D scans of real objects; the cliff, beach, turf, concrete platform and jetty use photographed surface textures, and the lawn is 16,000 separate blades. All from Poly Haven (CC0). The files a visitor gets are lighter copies made ahead of time (`showcase/README.md`, "The 3D view, prepared ahead of time").

- **The landing film** (`src/pages/studio.ts` picks the matches and cameras; `showcase/pathtrace/` renders them): the site's own scene and every recorded robot position, path traced on a GPU, so the light, soft shadows and reflections are worked out the way real light behaves. Each frame takes four to five seconds: a clean picture would need a few thousand light paths per pixel, so it uses 64 and a denoiser removes the rest of the grain. Motion blur is up to 16 in-between pictures per frame, more when the camera moves fast. `showcase/film.mjs` is the quick version, drawn by the browser's own 3D view.
- **Replays**: each bot page opens on recorded video of three featured matches (fastest win, fastest loss, a draw), filmed with the live viewer's camera by `showcase/clips.mjs`. The page runs the match itself alongside, following the video's clock, so the network panels match the picture. Any other match draws the same world live in 3D. Where 3D cannot run, a photo of the same ring takes its place, with pictures of the robots from 72 sides drawn on it (`src/replay/still.ts`). There is no note about it: it should look like part of the site.
- **Robots**: low, machined sumo robots, not characters. No face: a dark sensor visor wraps across the front, with a bright segment that turns toward the opponent (it follows the same bearing the network is given). The body has 16 flat sides in the bot's colour, semi-matte, with a dark bolted top plate carrying a status light, heat sink and modules; bolts round the skirt, access panels with status lights on the rear quarters, cables from the battery, a whip antenna and a spinning scanner. The wheels turn with the power the brain is sending, and the status light brightens with effort.
- **Baked light** (`lighting.ts`): the finished island was photographed in all directions from the middle of the ring, with the robots left out. That picture (`light.webp`, made by `showcase/light.mjs`) supplies every reflection and the ambient light, so the robots reflect the real lanterns, trees and sky.
- **Live light**: the photographed sky, a low sun with soft shadows, and four lanterns.
- **Labels over the ring**: the names (top left) and the clock (top right) are the same two dark glass pills on every page that shows a match (`.hud-sides` and `.hud-clock` in `base.css`).
- **Finishing**: corners and contact points are shaded, and anything brighter than white (lanterns, cores, glints) gets a soft glow. On phones the corners go without, and the glow is a soft picture laid over each lantern. The film adds depth of field.
- **Performance**: a live view draws at most 1.5 million pixels per frame; on a large or high-density screen the picture is drawn smaller and scaled up. If it runs below about 50 frames a second for a couple of seconds the budget steps down, and up again when there is time to spare. If the lowest step is still too slow, the view moves to the next level (full, light, still) without stopping the match. The shadows of the island are drawn once and kept; only the robots' and the rope's are redrawn, every second frame, like the sea's mirror image. The island is cut into six slices, so what is behind the camera is not drawn.
- **Loading**: the landing page ships only its own code. Other pages load theirs on first visit (or when a link to them is pointed at), and three.js only comes when a match is drawn live in 3D (a recorded clip needs none). Pictures are decoded off the main thread, and the island's shaders are compiled in the background before it is shown. A phone downloads about 2.6 MB for the 3D view. `preload.ts` puts a short script in the page that asks for the results and the opened page's own code straight away; `data.ts` picks up those same requests, so no file is fetched twice. Data files no page reads (the model selection files, the sprint league, the logs) are left out of the build (`vite.config.ts`).
- The ring is a plain dark mat with a rope edge that shrinks with the real ring.

## Roster and lists

- Entrants are never shown as cards with a coloured edge. Lists of entrants (the Bots page, the landing results) are full-width rows separated by hairlines; the whole row is the link.
- Each page has one job, so the same numbers are not repeated: the leaderboard says how the entrants did (places, scores, ranges, head to head), and the Bots page says who they are and how each was made (picture, drawing of the network, how it learned, size, training time). The Method page covers the rules, the scoring and the limits, and leaves each entrant's training to its own page.
- A row on the Bots page carries: place in the display font, a colour dot, name (only my own row is labelled, "My entry"), the tagline, a network glyph and how it was made. The landing page lists the entrants by the company behind them, as small tiles with their glyph. The glyph (`netGlyph` in `src/ui/shared.ts`) draws one bar per layer on one shared square-root scale, so shapes compare across entrants and a very wide layer does not flatten the rest.
- Hover and focus: a wash in the entrant's colour wipes in from the left, the arrow slides and turns orange, focus adds the orange ring.
- The Bots page opens on a full-width group picture (`src/ui/lineup.ts`, pictures in `data/lineup/`, path traced like the film): every robot in the ring in finishing order, first place at the front. Each robot is a link; its name tag shows on hover. The list below has the same links, so the picture is skipped by the keyboard and by screen readers. Phones get a taller picture of the same robots in rows, without tags.
- Share bars sit on a 0 to 100% track with a tick at 50% (an even record); bars grow and numbers count up once, when the list scrolls into view. Reduced motion shows final values.
- Below the list, a chart (`src/ui/size-chart.ts`) sets the size of each network against its share of points. Every dot is named beside it (the most crowded dots pick a side first), shows its numbers on hover or focus, and links to its bot.
- The Method page builds its "On this page" contents from its h2s at mount time.
- Styles live in `src/styles/roster.css`.

## Leaderboard and baselines

- Places are large, light numbers in the display font; the first three have a gold, silver and bronze tone. A share of points (`score` in `src/ui/shared.ts`) is a large whole number with small decimals, the same on the landing page and the leaderboard. Won, drawn and lost are plain figures in the text font.
- My network has a memory the agents were not allowed, so the text says so. There is one table; the result among the agents alone is a sentence on the Method page (from the `sensors` part of `results/intervals-open.json`).
- Baselines (an untrained network and the four practice bots, from `results/baselines-open.json`) sit in the leaderboard where their share puts them: muted text, a dashed dot, a dash instead of a rank, not clickable.
- Leaderboard names use the entrant's colour dot, the same as every other list.
- 95% ranges come from `results/intervals-open.json` (`showcase/intervals.ts`: 4,000 redraws of the 100 starting positions, both sides of a start kept together). Each row shows its range as an orange mark on one shared scale (15 to 75% of the points, with a tick at 50%), the range as text, and the range of ranks. Records against the practice bots are on the bot pages, not here, so the whole table fits. On phones the rank range, points and average win time are hidden; below 480px so is W-D-L.

## Navigation and routes

- **Name**: "Sumo Bot Neural Networks". In the nav it is the ring mark (the ring from above with two robots, also the favicon and the footer brand) plus the name. Below 560px the name is visually hidden and the mark stands for it; screen readers still read the full name.
- **Bar**: a floating glass capsule (56px tall, inset 12px from the top, max 1180px wide, pill radius), the same language as the "now playing" pill at the bottom. Over a full-width picture (the landing page and Bots) it has no panel at first: the links sit on the picture with a soft shade behind them, lined up with the title. After 24px of scrolling the glass opens out from the middle. Other pages scroll under a soft fade from the background colour instead of a hard edge.
- **Now playing**: the landing pill names only the two robots in the current film match. It fades out while text is behind it, so on phones it mostly shows over the opening film.
- **Text start**: from 901px wide, the landing chapters start on the same left edge as the nav; the opening text stops at 180px so it keeps clear of the robots.
- **Current page**: a 2px orange bar under its link, grown in from the left; the link also gets `aria-current="page"`. Bot pages mark "Bots".
- **Reading progress**: a faint orange hairline along the bottom edge of the nav, shown only when the page is at least half a screen taller than the window.
- **Skip link**: "Skip to content" is the first thing a keyboard reaches; it slides in at the top left when focused.
- **Focus**: every control has the orange `:focus-visible` ring. After a route change, focus moves to the new page's `h1` (or `#app`) without scrolling, so screen readers announce the new page; headings take focus but show no ring, since they are not controls.
- **Tab titles**: "Page · Sumo Bot Neural Networks"; a bot page uses the bot's name; the landing page uses the full title.
- **Route changes**: the new page fades in over 420 ms while its content rises 12px into place (`src/main.ts`); the nav holds still. The first load, `#/studio` and "reduce motion" get no transition.
- **Not found**: an unknown address shows a short message with buttons back to the start and to every page.
- **Test arena**: `#/arena` (also `?a=<id>&b=<id>` to preselect). On phones its nav link is hidden for room; the footer and every bot page link to it.
- **Past the ends of a page**: pulling past the top or bottom does nothing (`overscroll-behavior-y: none`), so nothing shows behind the page.
- `#/studio` is the film's recording stage: no nav, footer, skip link, progress line, transition or focus moves.

## Test arena

The test arena is a page of the site (`src/pages/arena.ts`), not a separate app. It used to be the light "sumo island" app at the repo root, deployed on its own; that app still exists in the repo but the site no longer links to it.

- **Setup**: format (1 vs 1, 4 or 6 bots), a starting position (seed, with New for a random one), and one menu per bot: the entrants, the practice bots, and any network file loaded from the visitor's computer. A loaded file is checked with the arena's own loader and kept in memory only; it never leaves the browser. Seeds are whole numbers up to 4294967295, and anything else gets a short message. A bot picked twice gets a spare colour and a number after its name.
- **Running**: the match starts paused at its starting positions, with every network already showing its first decision. Start or Pause, Restart, Step (one decision, 1/20 s), speeds 0.5x to 4x, and sensor lines. The stage is the same live view as the replays (3D, or the photo of the ring when 3D is not available), and every network gets a live panel underneath.
- **Below**: results from this visit, newest first (up to eight), and the rules, read from `RULES` so they always match the simulation.
- The address keeps the first two bots (`#/arena?a=&b=`), so a match-up can be shared; loaded files are left out.

## Drive

`#/drive` (`src/pages/drive.ts`, `src/replay/drive.ts`): the visitor drives a robot against any network, with the arrow keys or WASD, a gamepad, or an on-screen pad on phones. Same arena, same rules, same 20 decisions a second.

- **Your turn**: the landing page ends on a full window seen from behind the visitor's orange robot (`src/pages/home-turn.ts`, `turn.css`, pictures in `data/turn/`, path traced by `showcase/pathtrace/turn.py`). A row of dots, first place to last, chooses the rival, starting on the winner, and the robot across the ring takes that entrant's colour: only a small piece of the picture is swapped. The first time it comes into view the rival runs through all the colours. The button, or W, opens Drive with `go=1`, which fills the window and starts the countdown as soon as the ring has loaded. The film rests while this picture covers it.
- **The ring in a window**: Drive opens with the title, the row of rivals and the live ring in a frame, all on the first screen, seen from the camera the match is played with. One button in the middle of the ring says "Click to drive" ("Tap to drive" on touch screens), and a click anywhere on the ring does the same. Until the live ring has loaded, the frame shows a picture of the same ring from the same place (`data/turn/ring-wide.webp` and `ring-tall.webp`, taken from the running site by `showcase/ring.mjs`; take them again if the ring or the camera changes). If the ring cannot load, the button becomes "Try again". Nothing starts by itself unless the visitor came from "Take the wheel".
- **Rivals**: a row of robot pictures, one per entrant (`data/portraits/`, path traced by `showcase/pathtrace/portraits.py`, or worked out from the traced ones by `showcase/pictures.py`), first place to last, starting on the winner. Under 1080px the row slides. The result card offers an easier one after a loss and the next one up after a win.
- **Everyone's record** (`src/ui/shove.ts`, `shove.css`, drawn in `src/ui/shove-ink.ts`): all visitors against one robot, as a pen-and-ink drawing in the hand of the footer. The two robots stand nose to nose on the ring where the points are split, and the ring is cut through below them to show the matches so far: hatched one way in orange for won, dots for drawn, hatched the other way in the rival's colour for lost. The robot is the real machine from the side, in cream outlines, with its colour carried by the hatching. On the card after a match the drawing inks itself in at the record before, then comes to life: every line is drawn three times and shown in turn, so it shimmers like hand-made animation. They back off and charge, whoever won gets its plough under the other, lifts it, drives it back and drops it (in a draw both rear up), and they settle at the record after, with light over the winner and smoke over the loser. The drawing is still again after about three seconds. With "reduce motion" only the finished drawing shows. Under the ring it follows the chosen rival. It is only there when a database is connected (`src/backend.ts`).
- **Full window**: the frame opens until it fills the window, then the countdown runs. Escape or the arrow in the top left puts it back in the page with the same rival chosen. A match left early does not count.
- **Its network**: during a match on a wide screen, a tick box shows the opponent's network over the ring. Before a match the panel under the ring shows its first decision, so it is never blank.
- **Record**: "You, as an entrant" shows where the visitor's share would sit in the table, with a wide band after few matches. It stays in the browser.
- **Menu**: the Drive link is an orange button in the menu, and an outline while Drive is open.
- **Take over**: the replays on the bot pages and Matches have a "Drive from here" button. It opens the same match at that moment with the visitor in the chosen robot, and the result card says what happened in the recording.
- **Share**: a finished match can be copied as a link. The link holds the visitor's inputs, so it replays the match exactly.
- **Sound**: made in the browser (`src/replay/sound.ts`), off until switched on. A quiet motor hum per wheel, tyre noise that follows speed, knocks scaled by how hard the robots meet, the sea in the background, wooden clappers for the countdown, a drum at the start and when the ring starts to shrink, and a short ending for a win, a loss or a draw.

## Looking inside

- **Decision map** (`src/ui/decision-map.ts`, on each bot page): the ring from above, showing what the network would do with the opponent standing at each spot. Drag a robot and the whole map is worked out again.
- **Match dots** (`src/ui/match-dots.ts`, on Matches): every scored match as one dot, arranged by length, by winner or by pairing. The sentence above says how to read the view, "By length" has labelled axes and notes on the drawing, and the colour key picks out one network. A dot opens its match.
- **Neurons off** (test arena): click a neuron in a live panel to switch it off and see how the robot copes. It works on a copy; the network itself is never changed. Layers too wide for one line of dots are drawn as a few lines side by side, and for those the wires to the wheels show the five strongest, measured against the strongest one (`src/replay/brain.ts`).
- **Fighting in reverse** (a landing page chapter): one bar per entrant for the share of its winning pushes made while driving backwards, from `results/facing-open.json` (`showcase/facing.ts`). Orange is the share made in reverse; the top three names are brighter.
- **Jump** (`src/ui/jump.ts`): Cmd/Ctrl+K or / finds any page, entrant or pairing. Keyboard only; there is no button for it in the menu.

## Footer

A pen-and-ink field sketch runs the full width: one robot shoving the other toward the rope, the sun low on the sea, a lantern and a fir on the island's edge. Three margin notes, like the labels on a technical drawing, name what it shows (15 sensors in, 2 wheel powers out, the ring narrowing from 30 s), with the caption "fig. 1, the push".

- **Ink**: cream lines at two weights (outlines, and finer hatching for shade, shadow and rock), dark paper fills so near lines hide far ones, and the interface orange only for light: the pusher's lamp and antenna, the lantern, and the spark where the ploughs meet. Each line has a small fixed wobble so it reads as drawn by hand, the same on every visit.
- **Motion**: the first time the footer comes into view, the sketch inks itself in, stroke by stroke in the order it was drawn (about 2.5 s). After that, while it stays on screen, the pusher shoves every few seconds and the other robot gives a little ground, and the lantern flame flickers. With "reduce motion" the drawing is simply there, still.
- **Phones**: the sketch crops to the two robots and the margin notes are hidden, since they would be too small to read.
- Below it, three parts on a grid: the brand with its ring mark and one line about the project; an "Explore" column listing the pages and the test arena; and a "Built by" column with Junpei Urata's name and a link to the LinkedIn profile (a line-drawn LinkedIn mark, new tab). Column labels are small mono text, not uppercase. Every footer link uses one style (`.foot-link`): muted, turning cream with a hand-drawn orange squiggle drawn under it on hover or keyboard focus. A mono base line, aligned to the content edges, holds the credit and "Back to the top" (which also moves focus back to the page heading).
- **Phones**: the brand and note span the width; the two columns sit side by side beneath, with taller touch targets.

## Code layout

| Folder | What is in it |
| --- | --- |
| `src/main.ts` | Starts the site and picks the page for the address. |
| `src/data.ts`, `src/content.ts` | Loading the results, and all the page text. |
| `src/pages/` | One file per page: home (its film and its last section are files of their own), leaderboard, matches, bots, bot, method, arena, drive, my-network, studio. |
| `src/ui/` | Small shared pieces: roster rows and glyphs, the contents list, the footer drawing, the decision map, match dots, the size chart and the jump box. |
| `src/replay/` | Replaying matches: the arena code (`sim.ts`), the match runner (`engine.ts`, 2 to 6 bots), the live stage shared by the viewer and the test arena (`live.ts`: 3D, or `still.ts` without it), the network panels (`panels.ts`), the network diagram, exact maths. |
| `src/world/` | The 3D ring, robots, lights and scenery. |
| `src/styles/` | `base.css` (tokens and layout), `roster.css`, `turn.css` (the end of the landing page), `my-network.css`, `features.css` (drive, decision map, match dots), `touch.css` (bigger tap areas on touch screens). |

