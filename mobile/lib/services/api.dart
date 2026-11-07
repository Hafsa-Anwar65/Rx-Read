import 'dart:convert';

import 'package:http/http.dart' as http;

import '../config.dart';
import '../models.dart';

class ApiException implements Exception {
  final String message;
  ApiException(this.message);
  @override
  String toString() => message;
}

class Api {
  static Uri _u(String path, [Map<String, String>? q]) =>
      Uri.parse('$apiBase$path').replace(queryParameters: q);

  /// Wakes the server (avoids a cold start during the demo).
  static Future<bool> health() async {
    try {
      final r = await http.get(_u('/health')).timeout(const Duration(seconds: 15));
      return r.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  /// Uploads the (already compressed) photo and returns the verified schedule.
  static Future<ScanResult> scan(String imagePath) async {
    final req = http.MultipartRequest('POST', _u('/scan'))
      ..files.add(await http.MultipartFile.fromPath('file', imagePath));
    try {
      final streamed = await req.send().timeout(const Duration(seconds: 70));
      final res = await http.Response.fromStream(streamed);
      return _parse(res);
    } on ApiException {
      rethrow;
    } catch (_) {
      throw ApiException("Can't reach the server. Check your internet and try again.");
    }
  }

  /// Sample result from the server's built-in demo data (no AI key needed).
  static Future<ScanResult> demo() async {
    try {
      final res = await http.get(_u('/demo')).timeout(const Duration(seconds: 30));
      return _parse(res);
    } on ApiException {
      rethrow;
    } catch (_) {
      throw ApiException("Can't reach the server.");
    }
  }

  static Future<List<Map<String, dynamic>>> searchMedicines(String q) async {
    if (q.trim().length < 2) return [];
    try {
      final res = await http.get(_u('/medicines/search', {'q': q})).timeout(const Duration(seconds: 15));
      if (res.statusCode != 200) return [];
      return List<Map<String, dynamic>>.from(jsonDecode(res.body));
    } catch (_) {
      return [];
    }
  }

  static ScanResult _parse(http.Response res) {
    Map<String, dynamic> body;
    try {
      body = Map<String, dynamic>.from(jsonDecode(utf8.decode(res.bodyBytes)));
    } catch (_) {
      throw ApiException('Unexpected server response (${res.statusCode}).');
    }
    if (res.statusCode != 200) {
      throw ApiException(body['detail']?.toString() ?? 'Server error (${res.statusCode}).');
    }
    return ScanResult.fromJson(body);
  }
}
