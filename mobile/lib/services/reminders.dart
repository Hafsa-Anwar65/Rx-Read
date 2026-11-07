import 'dart:async';

import 'package:flutter_local_notifications/flutter_local_notifications.dart';
import 'package:timezone/data/latest_all.dart' as tzdata;
import 'package:timezone/timezone.dart' as tz;
import 'package:url_launcher/url_launcher.dart';

import '../config.dart';
import '../models.dart';

/// Dose reminders as real phone notifications (they fire even when the app
/// is closed), plus "Add to Google Calendar" links as a second safety net.
class Reminders {
  static final _plugin = FlutterLocalNotificationsPlugin();
  static bool _ready = false;

  static const _details = NotificationDetails(
    android: AndroidNotificationDetails(
      'dose_reminders',
      'Dose reminders',
      channelDescription: 'Reminders to take your medicines',
      importance: Importance.max,
      priority: Priority.high,
    ),
  );

  static Future<void> init() async {
    if (_ready) return;
    tzdata.initializeTimeZones();
    try {
      tz.setLocalLocation(tz.getLocation('Asia/Karachi'));
    } catch (_) {}
    await _plugin.initialize(
      const InitializationSettings(android: AndroidInitializationSettings('@mipmap/ic_launcher')),
    );
    _ready = true;
  }

  static Future<bool> requestPermission() async {
    await init();
    final android = _plugin.resolvePlatformSpecificImplementation<AndroidFlutterLocalNotificationsPlugin>();
    return await android?.requestNotificationsPermission() ?? true;
  }

  // ---- ids: one block of 10,000 per prescription, so a prescription can be cancelled on its own
  static int _base(SavedPrescription p) => (p.id ~/ 1000) % 100000;
  static int _id(SavedPrescription p, int med, int slot, int day) =>
      _base(p) * 10000 + (med % 20) * 400 + slot * 100 + day;

  static String _body(Medicine m) {
    final food = switch (m.food) {
      'before' => ' • before food',
      'after' => ' • after food',
      'with' => ' • with food',
      _ => '',
    };
    return '${m.dose} ${m.form == 'unknown' ? 'dose' : m.form}$food\n${m.instructions.romanUrdu}';
  }

  /// Schedules every dose of every medicine. Returns how many were scheduled.
  static Future<int> scheduleAll(SavedPrescription p) async {
    await init();
    await cancel(p);
    var count = 0;
    final now = tz.TZDateTime.now(tz.local);

    for (var mi = 0; mi < p.medicines.length; mi++) {
      final m = p.medicines[mi];
      final slots = m.schedule.slots;
      for (var si = 0; si < slots.length; si++) {
        final t = slotTimes[slots[si]]!;
        var first = tz.TZDateTime(tz.local, now.year, now.month, now.day, t[0], t[1]);
        if (!first.isAfter(now)) first = first.add(const Duration(days: 1));
        final title = 'Time for ${m.title}';

        if (m.durationDays <= 0) {
          // No duration written: repeat every day at this time
          await _plugin.zonedSchedule(
            _id(p, mi, si, 99),
            title,
            _body(m),
            first,
            _details,
            androidScheduleMode: AndroidScheduleMode.inexactAllowWhileIdle,
            matchDateTimeComponents: DateTimeComponents.time,
          );
          count++;
        } else {
          final days = m.durationDays.clamp(1, 60);
          for (var d = 0; d < days; d++) {
            await _plugin.zonedSchedule(
              _id(p, mi, si, d),
              title,
              _body(m),
              first.add(Duration(days: d)),
              _details,
              androidScheduleMode: AndroidScheduleMode.inexactAllowWhileIdle,
            );
            count++;
          }
        }
      }
    }
    return count;
  }

  static Future<void> cancel(SavedPrescription p) async {
    await init();
    final pending = await _plugin.pendingNotificationRequests();
    for (final r in pending) {
      if (r.id ~/ 10000 == _base(p)) await _plugin.cancel(r.id);
    }
  }

  /// Demo button: fires in [seconds] while the app is open. Uses a timer
  /// rather than the alarm system so it is exactly on time on stage.
  static Future<void> testReminder(Medicine m, {int seconds = 60}) async {
    await init();
    Timer(Duration(seconds: seconds), () {
      _plugin.show(999999, 'Time for ${m.title}', _body(m), _details);
    });
  }

  /// Opens Google Calendar with a repeating event for one dose time.
  static Future<bool> addToCalendar(Medicine m, String slot) async {
    final t = slotTimes[slot]!;
    final now = DateTime.now();
    var start = DateTime(now.year, now.month, now.day, t[0], t[1]);
    if (start.isBefore(now)) start = start.add(const Duration(days: 1));
    final end = start.add(const Duration(minutes: 15));
    String fmt(DateTime d) =>
        '${d.year}${_2(d.month)}${_2(d.day)}T${_2(d.hour)}${_2(d.minute)}00';
    final recur = m.durationDays > 0 ? 'RRULE:FREQ=DAILY;COUNT=${m.durationDays}' : 'RRULE:FREQ=DAILY';

    final uri = Uri.https('calendar.google.com', '/calendar/render', {
      'action': 'TEMPLATE',
      'text': 'Take ${m.title}',
      'dates': '${fmt(start)}/${fmt(end)}',
      'ctz': 'Asia/Karachi',
      'recur': recur,
      'details': '${m.instructions.en}\n${m.instructions.romanUrdu}\n\nFrom RxRead. Confirm with your pharmacist.',
    });
    return launchUrl(uri, mode: LaunchMode.externalApplication);
  }

  static String _2(int n) => n.toString().padLeft(2, '0');
}
