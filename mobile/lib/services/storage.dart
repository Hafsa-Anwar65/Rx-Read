import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

import '../models.dart';

/// Saves prescriptions on the phone only. No login, nothing leaves the device
/// except the photo sent for scanning.
class Storage {
  static const _key = 'prescriptions_v1';

  static Future<List<SavedPrescription>> load() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getString(_key);
    if (raw == null) return [];
    try {
      return (jsonDecode(raw) as List)
          .map((e) => SavedPrescription.fromJson(Map<String, dynamic>.from(e)))
          .toList()
        ..sort((a, b) => b.createdAt.compareTo(a.createdAt));
    } catch (_) {
      return [];
    }
  }

  static Future<void> _saveAll(List<SavedPrescription> items) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_key, jsonEncode(items.map((p) => p.toJson()).toList()));
  }

  static Future<void> upsert(SavedPrescription p) async {
    final all = await load();
    all.removeWhere((x) => x.id == p.id);
    all.add(p);
    await _saveAll(all);
  }

  static Future<void> delete(int id) async {
    final all = await load();
    all.removeWhere((x) => x.id == id);
    await _saveAll(all);
  }
}
