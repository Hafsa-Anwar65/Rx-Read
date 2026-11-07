/// Backend URL. Change it here, or pass it at build time:
///   flutter run --dart-define=API_BASE=https://your-app.vercel.app
///   flutter run --dart-define=API_BASE=https://xxxx.ngrok-free.app   (backup)
const String apiBase = String.fromEnvironment(
  'API_BASE',
  defaultValue: 'https://rxread.vercel.app',
);

/// Default reminder times for each part of the day (24h).
const Map<String, List<int>> slotTimes = {
  'morning': [8, 0],
  'afternoon': [14, 0],
  'evening': [18, 0],
  'night': [21, 30],
};

const Map<String, String> slotLabels = {
  'morning': 'Morning',
  'afternoon': 'Afternoon',
  'evening': 'Evening',
  'night': 'Night',
};
