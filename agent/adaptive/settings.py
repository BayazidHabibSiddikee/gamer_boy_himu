PANEL = 'confirmation'
PANELS = {
    'development': ('black_hole_square', 'radius_raid', 'space_huggers',
                    'elematter', 'canvas_cruiser', 'puttlab'),
    'confirmation': ('g2048', 'zero_volt_x', 'bounce_back', 'canvas_td',
                     'a_dark_room', 'progress_knight', 'klondike', 'pulsegrid'),
    # Same eight game types as confirmation, with fresh seeds and full-game time.
    'sustain': ('g2048', 'zero_volt_x', 'bounce_back', 'canvas_td',
                'a_dark_room', 'progress_knight', 'klondike', 'pulsegrid'),
}
GAME_IDS = PANELS[PANEL]
SEEDS = ((417, 983) if PANEL == 'development' else
         (2027, 2369) if PANEL == 'sustain' else (1171, 1453))
SECONDS = 600 if PANEL == 'sustain' else 75
FRAME_SPACING = 1.0
print(PANEL, len(GAME_IDS), 'games,', len(SEEDS), 'seeds, two policies')
