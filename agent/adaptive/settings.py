PANEL = 'confirmation'
PANELS = {
    'development': ('black_hole_square', 'radius_raid', 'space_huggers',
                    'elematter', 'canvas_cruiser', 'puttlab'),
    'confirmation': ('g2048', 'zero_volt_x', 'bounce_back', 'canvas_td',
                     'a_dark_room', 'progress_knight', 'klondike', 'pulsegrid'),
}
PANELS['sustain'] = PANELS['confirmation']
PANELS['handoff'] = PANELS['development'] + PANELS['confirmation']
GAME_IDS = PANELS[PANEL]
SEEDS = {'development': (417, 983), 'confirmation': (1171, 1453),
         'sustain': (2027, 2369), 'handoff': (2741, 3187)}[PANEL]
SECONDS = 600 if PANEL == 'sustain' else 75
FRAME_SPACING = 1.0
print(PANEL, len(GAME_IDS), 'games,', len(SEEDS), 'seeds, two policies')
