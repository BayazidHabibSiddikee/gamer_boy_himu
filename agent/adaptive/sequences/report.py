if complete:
    reminders = {f"{r['game']}-{r['seed']}": r['events'].get('hold_reminders', 0)
                 for r in records if r['arm'] == candidate}
    summary['hold_reminders'] = reminders
    summary['episodes_with_reminders'] = sum(n > 0 for n in reminders.values())
    if not any(reminders.values()):
        summary['recommendation'] = 'No reminders sent. Keep V6.'
    elif min(per_game.values()) >= 0 and min(seed_delta) > 0 and np.mean(gains) >= 0.02:
        summary['recommendation'] = 'Check reminder timing and evaluate on a broader panel before submission.'
    else:
        summary['recommendation'] = 'Keep V6. Review paired raw scores and reminder counts.'
