import 'dart:async';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../models.dart';
import '../services/api.dart';
import '../services/storage.dart';
import 'review_screen.dart';
import 'schedule_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});
  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  static const _steps = [
    'Cleaning up the photo…',
    'Reading the handwriting…',
    'Checking medicine names…',
    'Building your schedule…',
  ];

  List<SavedPrescription> _saved = [];
  bool _busy = false;
  int _step = 0;
  Timer? _stepTimer;

  @override
  void initState() {
    super.initState();
    Api.health(); // wake the server early
    _reload();
  }

  @override
  void dispose() {
    _stepTimer?.cancel();
    super.dispose();
  }

  Future<void> _reload() async {
    final s = await Storage.load();
    if (mounted) setState(() => _saved = s);
  }

  Future<void> _run(Future<ScanResult> Function() job) async {
    setState(() {
      _busy = true;
      _step = 0;
    });
    _stepTimer = Timer.periodic(const Duration(seconds: 3), (_) {
      if (mounted && _step < _steps.length - 1) setState(() => _step++);
    });
    try {
      final result = await job();
      if (!mounted) return;
      if (!result.ok || result.medicines.isEmpty) {
        _error(result.message.isEmpty ? 'No medicines could be read.' : result.message);
        return;
      }
      await Navigator.push(context, MaterialPageRoute(builder: (_) => ReviewScreen(result: result)));
      _reload();
    } catch (e) {
      _error(e.toString());
    } finally {
      _stepTimer?.cancel();
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _pick(ImageSource source) async {
    // Resize + compress on the phone: keeps uploads under the server limit and makes scans faster
    final photo = await ImagePicker().pickImage(source: source, maxWidth: 1600, maxHeight: 1600, imageQuality: 80);
    if (photo == null) return;
    await _run(() => Api.scan(photo.path));
  }

  void _error(String msg) => showDialog(
        context: context,
        builder: (_) => AlertDialog(
          title: const Text("Couldn't read it"),
          content: Text(msg),
          actions: [TextButton(onPressed: () => Navigator.pop(context), child: const Text('OK'))],
        ),
      );

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        title: const Text('RxRead'),
        actions: [
          // Sample result from the server: backup for the stage demo
          IconButton(
            tooltip: 'Sample prescription',
            icon: const Icon(Icons.science_outlined),
            onPressed: _busy ? null : () => _run(Api.demo),
          ),
        ],
      ),
      body: _busy
          ? Center(
              child: Column(mainAxisSize: MainAxisSize.min, children: [
                const CircularProgressIndicator(),
                const SizedBox(height: 20),
                Text(_steps[_step], style: Theme.of(context).textTheme.titleMedium),
              ]),
            )
          : ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Card(
                  color: cs.primaryContainer,
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text('Your prescription, explained', style: Theme.of(context).textTheme.headlineSmall),
                      const SizedBox(height: 6),
                      const Text('Take a photo of your prescription. We explain it in Urdu and remind you of every dose.'),
                      const SizedBox(height: 16),
                      FilledButton.icon(
                        onPressed: () => _pick(ImageSource.camera),
                        icon: const Icon(Icons.photo_camera),
                        label: const Text('Scan prescription'),
                        style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(52)),
                      ),
                      const SizedBox(height: 8),
                      OutlinedButton.icon(
                        onPressed: () => _pick(ImageSource.gallery),
                        icon: const Icon(Icons.photo_library_outlined),
                        label: const Text('Choose from gallery'),
                        style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(48)),
                      ),
                    ]),
                  ),
                ),
                const SizedBox(height: 8),
                const Text(
                  'Tip: flat surface, good light, whole prescription in the frame.',
                  textAlign: TextAlign.center,
                ),
                if (_saved.isNotEmpty) ...[
                  const SizedBox(height: 24),
                  Text('Your prescriptions', style: Theme.of(context).textTheme.titleMedium),
                  for (final p in _saved)
                    Card(
                      child: ListTile(
                        leading: Icon(p.remindersOn ? Icons.alarm_on : Icons.alarm_off,
                            color: p.remindersOn ? cs.primary : null),
                        title: Text(p.medicines.map((m) => m.name).join(', '),
                            maxLines: 1, overflow: TextOverflow.ellipsis),
                        subtitle: Text('${p.medicines.length} medicines • '
                            '${p.createdAt.day}/${p.createdAt.month}/${p.createdAt.year}'),
                        trailing: const Icon(Icons.chevron_right),
                        onTap: () async {
                          await Navigator.push(
                              context, MaterialPageRoute(builder: (_) => ScheduleScreen(prescription: p)));
                          _reload();
                        },
                      ),
                    ),
                ],
              ],
            ),
    );
  }
}
