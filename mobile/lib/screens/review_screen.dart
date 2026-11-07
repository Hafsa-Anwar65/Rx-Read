import 'package:flutter/material.dart';

import '../models.dart';
import '../services/api.dart';
import '../services/reminders.dart';
import '../services/storage.dart';
import '../widgets.dart';
import 'schedule_screen.dart';

/// The safety step: the user sees what was read, fixes or confirms anything
/// flagged, and only then are reminders created.
class ReviewScreen extends StatefulWidget {
  final ScanResult result;
  const ReviewScreen({super.key, required this.result});
  @override
  State<ReviewScreen> createState() => _ReviewScreenState();
}

class _ReviewScreenState extends State<ReviewScreen> {
  late final List<Medicine> _meds = widget.result.medicines;
  Lang _lang = Lang.romanUrdu;
  bool _saving = false;

  int get _pending => _meds.where((m) => m.needsReview).length;

  Future<void> _changeName(Medicine m) async {
    final picked = await showDialog<Map<String, dynamic>>(
      context: context,
      builder: (_) => _MedicineSearchDialog(initial: m.name),
    );
    if (picked == null) return;
    setState(() {
      m.name = picked['brand'] ?? m.name;
      m.generic = picked['generic'] ?? '';
      m.purpose = picked['purpose'] ?? '';
      m.matched = true;
      m.flags = m.flags.where((f) => !f.contains('not recognised') && !f.contains('matched to')).toList();
      m.userChecked = true;
    });
  }

  Future<void> _confirm() async {
    setState(() => _saving = true);
    final p = SavedPrescription(
      id: DateTime.now().millisecondsSinceEpoch,
      createdAt: DateTime.now(),
      medicines: _meds,
    );
    final allowed = await Reminders.requestPermission();
    if (allowed) {
      await Reminders.scheduleAll(p);
      p.remindersOn = true;
    }
    await Storage.upsert(p);
    if (!mounted) return;
    if (!allowed) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Notifications are off. Turn them on in Settings, or use Add to Calendar.')),
      );
    }
    Navigator.pushReplacement(context, MaterialPageRoute(builder: (_) => ScheduleScreen(prescription: p)));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Check your medicines')),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(16, 8, 16, 120),
        children: [
          LangToggle(value: _lang, onChanged: (l) => setState(() => _lang = l)),
          const SizedBox(height: 12),
          if (_pending > 0)
            Card(
              color: Colors.orange.shade50,
              child: ListTile(
                leading: const Icon(Icons.info_outline, color: Colors.orange),
                title: Text('$_pending item${_pending == 1 ? '' : 's'} need${_pending == 1 ? 's' : ''} your check'),
                subtitle: const Text('Compare with the prescription, or ask your pharmacist.'),
              ),
            ),
          for (final m in _meds) _card(m),
          const SizedBox(height: 8),
          Text(widget.result.disclaimer, style: Theme.of(context).textTheme.bodySmall),
        ],
      ),
      bottomSheet: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: FilledButton.icon(
            onPressed: (_pending > 0 || _meds.isEmpty || _saving) ? null : _confirm,
            icon: _saving
                ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2))
                : const Icon(Icons.alarm_add),
            label: Text(_pending > 0 ? 'Check $_pending item${_pending == 1 ? '' : 's'} first' : 'Start reminders'),
            style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(54)),
          ),
        ),
      ),
    );
  }

  Widget _card(Medicine m) {
    final theme = Theme.of(context);
    final slots = m.schedule.slots;
    return Card(
      margin: const EdgeInsets.symmetric(vertical: 6),
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Expanded(child: Text(m.title, style: theme.textTheme.titleLarge)),
            ConfidenceBadge(m),
          ]),
          if (m.purpose.isNotEmpty) Text(m.purpose, style: theme.textTheme.bodyMedium?.copyWith(color: theme.hintColor)),
          const SizedBox(height: 8),
          Wrap(spacing: 6, children: [
            for (final s in slots) Chip(label: Text(s[0].toUpperCase() + s.substring(1)), visualDensity: VisualDensity.compact),
            if (m.schedule.whenNeeded) const Chip(label: Text('When needed'), visualDensity: VisualDensity.compact),
            if (m.durationDays > 0) Chip(label: Text('${m.durationDays} days'), visualDensity: VisualDensity.compact),
          ]),
          const SizedBox(height: 6),
          LangText(m.instructions.of(_lang), _lang, style: theme.textTheme.bodyLarge),
          const SizedBox(height: 6),
          Text('Written: "${m.rawText}"', style: theme.textTheme.bodySmall?.copyWith(fontStyle: FontStyle.italic)),
          if (m.flags.isNotEmpty && !m.userChecked) ...[
            const SizedBox(height: 8),
            for (final f in m.flags)
              Padding(
                padding: const EdgeInsets.only(bottom: 2),
                child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  const Icon(Icons.flag_outlined, size: 16, color: Colors.orange),
                  const SizedBox(width: 6),
                  Expanded(child: Text(f, style: theme.textTheme.bodySmall)),
                ]),
              ),
          ],
          const SizedBox(height: 4),
          Wrap(spacing: 4, children: [
            IconButton(tooltip: 'Read aloud', icon: const Icon(Icons.volume_up), onPressed: () => Speaker.say(m, _lang)),
            TextButton.icon(onPressed: () => _changeName(m), icon: const Icon(Icons.edit), label: const Text('Change name')),
            if (m.needsReview)
              TextButton.icon(
                onPressed: () => setState(() => m.userChecked = true),
                icon: const Icon(Icons.check),
                label: const Text('It is correct'),
              ),
            TextButton.icon(
              onPressed: () => setState(() => _meds.remove(m)),
              icon: const Icon(Icons.delete_outline),
              label: const Text('Remove'),
            ),
          ]),
        ]),
      ),
    );
  }
}

class _MedicineSearchDialog extends StatefulWidget {
  final String initial;
  const _MedicineSearchDialog({required this.initial});
  @override
  State<_MedicineSearchDialog> createState() => _MedicineSearchDialogState();
}

class _MedicineSearchDialogState extends State<_MedicineSearchDialog> {
  late final _ctrl = TextEditingController(text: widget.initial);
  List<Map<String, dynamic>> _results = [];

  @override
  void initState() {
    super.initState();
    _search(widget.initial);
  }

  Future<void> _search(String q) async {
    final r = await Api.searchMedicines(q);
    if (mounted && _ctrl.text == q) setState(() => _results = r);
  }

  @override
  Widget build(BuildContext context) => AlertDialog(
        title: const Text('Which medicine is it?'),
        content: SizedBox(
          width: double.maxFinite,
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            TextField(
              controller: _ctrl,
              autofocus: true,
              decoration: const InputDecoration(prefixIcon: Icon(Icons.search), hintText: 'Type the name'),
              onChanged: _search,
            ),
            const SizedBox(height: 8),
            Flexible(
              child: ListView(shrinkWrap: true, children: [
                for (final r in _results)
                  ListTile(
                    title: Text(r['brand'] ?? ''),
                    subtitle: Text('${r['generic'] ?? ''} • ${r['purpose'] ?? ''}'),
                    onTap: () => Navigator.pop(context, r),
                  ),
              ]),
            ),
          ]),
        ),
        actions: [TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel'))],
      );
}
