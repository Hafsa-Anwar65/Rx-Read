import 'package:flutter/material.dart';

import '../config.dart';
import '../models.dart';
import '../services/reminders.dart';
import '../services/storage.dart';
import '../widgets.dart';

class ScheduleScreen extends StatefulWidget {
  final SavedPrescription prescription;
  const ScheduleScreen({super.key, required this.prescription});
  @override
  State<ScheduleScreen> createState() => _ScheduleScreenState();
}

class _ScheduleScreenState extends State<ScheduleScreen> {
  Lang _lang = Lang.romanUrdu;
  SavedPrescription get p => widget.prescription;

  Future<void> _toggleReminders(bool on) async {
    if (on) {
      if (!await Reminders.requestPermission()) {
        _snack('Notifications are off. Turn them on in Settings, or use Add to Calendar.');
        return;
      }
      final n = await Reminders.scheduleAll(p);
      _snack('$n reminders set');
    } else {
      await Reminders.cancel(p);
      _snack('Reminders turned off');
    }
    setState(() => p.remindersOn = on);
    await Storage.upsert(p);
  }

  Future<void> _delete() async {
    await Reminders.cancel(p);
    await Storage.delete(p.id);
    if (mounted) Navigator.pop(context);
  }

  void _snack(String msg) {
    if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));
  }

  String _time(String slot) {
    final t = slotTimes[slot]!;
    final h = t[0] % 12 == 0 ? 12 : t[0] % 12;
    return '$h:${t[1].toString().padLeft(2, '0')} ${t[0] < 12 ? 'AM' : 'PM'}';
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final asNeeded = p.medicines.where((m) => m.schedule.whenNeeded).toList();

    return Scaffold(
      appBar: AppBar(
        title: const Text('Your schedule'),
        actions: [
          PopupMenuButton<String>(
            onSelected: (v) {
              if (v == 'test' && p.medicines.isNotEmpty) {
                Reminders.testReminder(p.medicines.first);
                _snack('Test reminder in 1 minute. Keep the app open.');
              }
              if (v == 'delete') _delete();
            },
            itemBuilder: (_) => const [
              PopupMenuItem(value: 'test', child: Text('Test reminder in 1 minute')),
              PopupMenuItem(value: 'delete', child: Text('Delete prescription')),
            ],
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          SwitchListTile(
            value: p.remindersOn,
            onChanged: _toggleReminders,
            title: const Text('Dose reminders'),
            subtitle: Text(p.remindersOn ? 'On, even when the app is closed' : 'Off'),
            secondary: const Icon(Icons.alarm),
          ),
          LangToggle(value: _lang, onChanged: (l) => setState(() => _lang = l)),
          for (final slot in slotTimes.keys) ...[
            if (p.medicines.any((m) => m.schedule.slots.contains(slot))) ...[
              const SizedBox(height: 16),
              Row(children: [
                Text(slotLabels[slot]!, style: theme.textTheme.titleLarge),
                const SizedBox(width: 8),
                Text(_time(slot), style: theme.textTheme.titleMedium?.copyWith(color: theme.colorScheme.primary)),
              ]),
              for (final m in p.medicines.where((m) => m.schedule.slots.contains(slot))) _row(m, slot),
            ],
          ],
          if (asNeeded.isNotEmpty) ...[
            const SizedBox(height: 16),
            Text('Only when needed', style: theme.textTheme.titleLarge),
            for (final m in asNeeded) _row(m, null),
          ],
          const SizedBox(height: 24),
          Text(
            'Times are suggestions for each part of the day. Follow your doctor if they gave exact times.',
            style: theme.textTheme.bodySmall,
          ),
        ],
      ),
    );
  }

  Widget _row(Medicine m, String? slot) => Card(
        margin: const EdgeInsets.symmetric(vertical: 4),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(14, 10, 6, 6),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(m.title, style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 4),
            LangText(m.instructions.of(_lang), _lang),
            Row(mainAxisAlignment: MainAxisAlignment.end, children: [
              IconButton(tooltip: 'Read aloud', icon: const Icon(Icons.volume_up), onPressed: () => Speaker.say(m, _lang)),
              if (slot != null)
                TextButton.icon(
                  onPressed: () => Reminders.addToCalendar(m, slot),
                  icon: const Icon(Icons.event),
                  label: const Text('Add to Calendar'),
                ),
            ]),
          ]),
        ),
      );
}
