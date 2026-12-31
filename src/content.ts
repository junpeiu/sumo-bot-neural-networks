// All the site's text, kept apart from the layout code. Numbers in double braces are filled in from
// the results (site/words.ts). After adding an entrant, showcase/claims.ts lists the sentences to rewrite.
export const HERO = {
  title: 'My neural network against {{agents}} AI agents.',
  body: 'I wanted to know if a person could still build a better neural network than an AI. So I designed one to drive a sumo robot, gave {{agents}} AI coding agents the same simulator and the same 90 minutes of training, and ran a full tournament between all {{everyone}}.',
};
export const SENSOR_GROUPS: [string, number, number][] = [
  ['Its own motion', 0, 3],
  ['The ring', 3, 6],
  ['The opponent', 6, 13],
  ['The match', 13, 15],
];
export const CHAPTERS = {
  premise: {
    title: 'The experiment',
    body: [
      'My entry is a network with a short memory. I designed it and wrote its training program myself, over several weeks of experiments. For this contest it started again from random weights and trained once, under the same limit as the agents: 90 minutes on the same laptop.',
      'The agents are {{agents}} models from {{makers}}. Each one worked alone, from the arena code and one rule sheet. It had an hour to design a network and write a training program, then one training run of up to 90 minutes.',
      'Once they were all trained, every network played every other one 200 times, from starting positions that none of them had trained on.',
    ],
  },
  rules: {
    title: 'Match rules',
    body: 'Two robots start on opposite sides of a round ring and try to push each other out. Every entrant gets the same robot and the same physics, and brings its own network to drive it.',
    tiles: [
      {
        value: '10\u00a0m',
        label: 'Ring width',
        note: 'Robots start 3.2\u00a0m from the centre, facing each other.',
      },
      {
        value: '0.86\u00a0m',
        label: 'Robot width',
        note: 'Two driven wheels. Same body and motors for every entrant.',
      },
      {
        value: '45\u00a0s',
        label: 'Match length',
        note: 'If both robots are still inside at 45 seconds, the match is a draw.',
      },
      {
        value: '30\u00a0s',
        label: 'Shrink begins',
        note: 'The ring narrows steadily from 10\u00a0m to 3.5\u00a0m between 30 and 45 seconds.',
      },
      {
        value: '20 / s',
        label: 'Decisions per second',
        note: 'A 20 Hz control loop: each step reads 15 sensor values and sets 2 wheel powers.',
      },
      {
        value: '1, ½, 0',
        label: 'Points for win, draw, loss',
        note: 'A robot loses when its centre crosses the ring edge.',
      },
    ],
  },
  sensors: {
    title: 'What a robot can sense',
    body: 'A robot has no camera. All it knows about the match is 15 numbers, each scaled to between -1 and 1. Directions are given as two numbers, called sin and cos in the list. The bars show the live readings of the robot that started on the left; right of centre is positive, left is negative.',
  },
  brain: {
    title: 'The network: 15\u00a0numbers\u00a0in, 2\u00a0wheel\u00a0powers\u00a0out',
    body: 'This is the network of the robot that started on the left. The first column holds the inputs. Every dot after it is a neuron: it takes a weighted sum of the values feeding into it, adds a bias and passes the total through tanh, which squashes it to between -1 and 1. Orange is positive, blue is negative. Training only ever changes the weights and biases: {{fewest weights}} of them in the smallest network here, {{most weights}} in the largest.',
  },
  shrink: {
    title: 'Why the ring shrinks',
    body: 'Two identical robots pushing head-on are evenly matched, so without a time limit many matches would never end. From 30 seconds the ring narrows, and whoever stands further from the centre goes out first. That makes position matter as much as pushing. In this tournament {{bell}} of the {{matches}} matches still reached the 45-second bell with both robots inside, which counts as a draw.',
  },
  entrants: {
    title: 'How the networks learned',
    body: 'Every entrant wrote a training program, and that program found the weights by playing practice matches, often millions of them.',
    how: 'My network and {{other agents}} of the agents used a form of evolution: make many slightly altered copies of the network, play each one, and move toward the copies that did best. Claude Opus 5.6 used reinforcement learning, which judges every single decision and makes the ones that helped more likely.',
  },
  result: {
    title: 'How the tournament finished',
    body: 'Claude Opus 5.6 took {{share claude-opus-5.6}} of the points and lost only {{losses claude-opus-5.6}} of its {{each}} matches. My network came {{place junpei}} with {{share junpei}}, ahead of the other {{other agents}} agents. Two thirds of its losses came from GPT-6 Luna, the network that finished last.',
  },
  resultNote:
    'Each entrant trained only once, so a second run could finish in a different order. The winner has the most weights and is the only one trained with reinforcement learning, and one run cannot tell whether either of those is why it won. I also had advantages the agents did not: weeks to work on my design, and a memory.',
  facing: {
    title: 'The best three fight in reverse',
    body: 'The robots in the simulation are round and their motors push equally hard both ways, so they have no real front. The visor and the plough in the pictures only show which way a robot is pointing. All three networks that finished on top learned to back into their opponent, including Claude Opus 5.6, even though it earned a small bonus for facing its opponent early in its training.',
    after:
      'Every match that GPT-6 Luna won was won in reverse too, and it still finished last, so driving backwards does not explain the top three on its own.',
  },
  turn: {
    title: 'Your turn',
    body: 'The orange robot is yours. Pick one of the networks and see if you can push it out of the ring.',
    also: 'You can also open any match, pause it at a moment you like and take over one of the robots from there.',
  },
};
// Bots page
export const SIZE = {
  title: 'Does a bigger network do better?',
  body: 'The largest network won and the smallest finished last. In between, size says little: the second and third largest came {{place grok-4.7}} and {{place gemini-4-carbon}}, and one with only 434 weights and biases came {{place gpt-6-astra}}.',
};
export const METHOD = {
  intro: 'How the experiment was run, how it was scored and where its limits are.',
  sections: [
    {
      title: 'Task',
      items: [
        'Each entrant builds a neural network that drives a two-wheeled sumo robot. Twenty times a second the network reads 15 sensor values and sets two wheel powers.',
        'The rules for the agents ask for a plain feed-forward network of at most 8 layers, 512 neurons per layer and 500,000 weights, with no memory or hand-written logic at run time. The arena applies tanh at every layer, so every output lies between -1 and 1.',
        'Two robots, each 0.86\u00a0m wide, start 3.2\u00a0m from the centre of a 10\u00a0m ring, facing each other. Every start is moved at random by up to 8\u00a0cm each way and turned by up to 5 degrees.',
        'A robot loses when its centre crosses the ring edge. A match lasts 45 seconds, and from 30 seconds the ring shrinks steadily to 3.5\u00a0m wide. It is a draw if both robots are still inside at 45 seconds or go out at the same instant.',
      ],
    },
    {
      title: 'The AI agents',
      items: [
        '{{Agents}} models took part: {{roster}}.',
        'Each worked in a fresh session, in its own folder with a copy of the arena code and the same rule sheet. It was told not to look at anything else on the computer, and that it would be ranked against the other entrants.',
        'Each had up to an hour to design a network and write a training program, then exactly one official training run: from random weights, at most 90 minutes, at most 10 parallel workers, stopping by itself. Time lost to problems was not given back.',
        'They could train only against four hand-written practice bots and their own networks, with no machine-learning libraries, pretrained weights, web access or helper agents.',
        'The runs took place one at a time on the same laptop (Apple M4, 10 cores), with no other heavy work planned. Each agent then handed in its frozen network, its code and a summary of how it trained. The bot pages are based on those summaries.',
      ],
    },
    {
      title: 'My entry',
      items: [
        'I designed the network and wrote its training program myself, over several weeks. I tried several designs, and chose this one after seeing how each did against the seven agents that had finished by then.',
        'It is the one entry with a memory: besides the 15 sensors, it gets 21 numbers worked out from the last few seconds of readings.',
        "For this comparison it was trained once more from random weights, under the agents' limits. An AI agent carried out that run, changing only what the rules allowed: the random start, the seed ranges reserved for this run, the time and worker limits, and file paths. None of my earlier networks was used, as a starting point or as an opponent.",
      ],
    },
    {
      title: 'Scoring',
      items: [
        'Every pair plays 200 matches: 100 starting positions, each from both sides. With {{entrants}} entrants that makes {{pairs}} pairs and {{matches}} matches. A win scores 1, a draw one half and a loss 0, and the leaderboard ranks by share of the {{each}} points each entrant could have taken.',
        'No entrant trained or tested on those starting positions. They are close to each other, though: in {{pairs that always ended the same}} of the {{pairs}} pairings all 200 matches ended the same way.',
        'Each share has a 95% range from a bootstrap, which repeats the scoring on 4,000 random redraws of the 100 starting positions. The ranges are at most about one percentage point either side. First and second place hold in every redraw. Third and fourth are too close to call: GPT-6.1 Sol stays ahead of Claude Opus 5.5 in {{ahead gpt-6.1-sol}} of them.',
        'Close matches also depend on tiny rounding differences. When I replayed everything with slightly different rounding, about one result in ten changed. First and second place stayed put, but some places in the middle swapped.',
        'An untrained network and the four practice bots played every entrant too, as baselines. They show where no skill and simple scripted play land: {{baseline random}} of the points for the untrained network and {{baseline guardian}} for the best practice bot, Guardian. They are not ranked, and matches against them score no points.',
        "Every replay comes from the simulation code that scored the tournament. The landing-page film and some of the replays are recordings of scored matches; the other replays run live in your browser. The pictures show the simulation's map mirrored, so the wheel it calls left is on a robot's right side.",
      ],
    },
    {
      title: 'Limitations',
      items: [
        'Each entrant trained once. A single run cannot separate the quality of a model from luck or one design choice, and the 95% ranges say nothing about how a second run would turn out.',
        'I had several advantages over the agents. I spent weeks on my design while each of them was given an hour, my network has a memory they were not allowed, and I picked it from several designs after testing them against seven of the finished agents. It never trained against any of them. Leaving my network out does not change who comes first: counting only the {{agent matches}} matches among the {{agents}} agents, Claude Opus 5.6 leads with {{lead among agents}}.',
        'Claude Opus 5.6 finished about 6 percentage points ahead of my network, but head to head they were close: it won {{wins claude-opus-5.6 junpei}} of their 200 matches and the other {{draws claude-opus-5.6 junpei}} were draws. The gap comes from the other opponents. More than half of it is GPT-6 Luna, which finished last, yet won {{wins gpt-6-luna junpei}} of its 200 matches against mine and none against Claude Opus 5.6.',
        'The winner differs from the rest in more than one way. It has the most weights and biases, {{most weights}}, although its left and right halves mirror each other, so only about half of them were learned separately. It is also the only one trained with reinforcement learning. This experiment cannot say which of these mattered.',
        'Claude Opus 5.6 was the last to enter, on 25 December 2026, when I already knew the other results. It was not told them. The log of its session shows that it worked only inside its own folder and saw no notes about this project.',
        'The sessions were not set up identically. For some agents, including Claude Opus 5.6, Grok 4.7 and GPT-6.2 Astra, I added a line or two of encouragement to the prompt, such as asking them to be creative. Some, including Claude Opus 5.6, ran with my usual coding plugins switched on, though its log shows that it called none of them.',
        'The hour for building was not kept evenly. Grok 4.7 took more than two and a half hours, and Gemini 4 Carbon worked across two nights. GPT-6.1 Sol, Gemini 4 Neon and GPT-6.2 Astra had gaps of two to seven hours between their first prompt and their official run, mostly from interruptions or waiting for the laptop. Grok 4.7 and GPT-6.2 Astra stopped partway and were told to continue.',
        'Each program chose when to stop training, between 75 and 90.4 minutes. Only Grok 4.7 went over the limit, by 0.4 minutes, because its last round of training finished late. It had also restarted its official run once, after 4 minutes.',
        'Most matches are draws: {{bell}} of the {{matches}} reached the 45-second bell. A few decisive matches can swap close neighbours, and 3rd and 4th place are only 4 points apart out of {{each}}.',
        'Doing well against the practice bots did not always carry over to the tournament. Grok 4.7 won 3,997 of its 4,000 self-check matches against them, then finished {{place grok-4.7}} here and lost all 200 of its matches to Claude Opus 5.5.',
        'Seven of the {{agents}} models had also taken part in an earlier round with other limits. I set those results aside and started every model again in a fresh session under these rules. One more agent, GPT-6.1 Terra, was dropped after its run was abandoned partway.',
      ],
    },
  ],
  evolution: {
    title: 'How evolution strategies work',
    intro:
      'Every entrant except Claude Opus 5.6 trained with some form of evolution. It needs no labelled examples and no backpropagation, only a way to score a network by playing matches.',
    steps: [
      'Start with a network whose weights are random. It drives badly.',
      'Make many copies, each with every weight nudged by a small amount of random noise. Most entrants used mirrored pairs, one copy with the nudge added and one with it subtracted (antithetic sampling).',
      'Play each copy in practice matches and give it a score, its fitness.',
      "Move the original network's weights toward the copies that scored well and away from the ones that scored badly. Many entrants used each copy's rank rather than its raw score and took the step with the Adam optimiser.",
      'Repeat for hundreds or thousands of generations. Behaviour that wins more often accumulates.',
    ],
    outro:
      'Some entrants used a genetic variant instead, keeping the best copies outright rather than averaging toward them. Four agents first taught their network basic steering from examples. The rest of the difference is in who the copies practised against, what earned a good score, and how the final network was picked from the many saved along the way.',
  },
  reinforcement: {
    title: 'How reinforcement learning works',
    intro:
      'Claude Opus 5.6 took a different route. Evolution gives a whole network one score, while reinforcement learning looks at each decision the network makes and works out whether it helped.',
    steps: [
      'Start with random weights here too, and let the network play. A little randomness is added to its wheel powers, so it sometimes tries something better than what it knows.',
      'A second network, the critic, watches and learns to guess how well things will go from each position.',
      'Compare what happened with what the critic expected. A decision counts as good when things went better than expected after it, and bad when they went worse.',
      'Use backpropagation to nudge every weight so the good decisions become more likely and the bad ones less likely. The method used here, PPO (proximal policy optimisation), limits how far one update can go, which keeps learning steady.',
      'Repeat. Claude Opus 5.6 did this about 6,200 times, learning from about 1.2 billion decisions.',
    ],
    outro:
      'The critic is only used in training. The robot that competes here is a plain network like all the others.',
  },
};
