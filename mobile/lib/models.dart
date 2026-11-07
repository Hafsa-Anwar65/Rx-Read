// Mirrors the backend's ScanResponse / Medicine JSON.

enum Lang { en, romanUrdu, urdu }

extension LangLabel on Lang {
  String get label => switch (this) {
        Lang.en => 'English',
        Lang.romanUrdu => 'Roman Urdu',
        Lang.urdu => 'اردو',
      };
}

class Schedule {
  bool morning, afternoon, evening, night, whenNeeded;

  Schedule({
    this.morning = false,
    this.afternoon = false,
    this.evening = false,
    this.night = false,
    this.whenNeeded = false,
  });

  factory Schedule.fromJson(Map<String, dynamic> j) => Schedule(
        morning: j['morning'] == true,
        afternoon: j['afternoon'] == true,
        evening: j['evening'] == true,
        night: j['night'] == true,
        whenNeeded: j['when_needed'] == true,
      );

  Map<String, dynamic> toJson() => {
        'morning': morning,
        'afternoon': afternoon,
        'evening': evening,
        'night': night,
        'when_needed': whenNeeded,
      };

  List<String> get slots => [
        if (morning) 'morning',
        if (afternoon) 'afternoon',
        if (evening) 'evening',
        if (night) 'night',
      ];
}

class Instructions {
  final String en, romanUrdu, urdu;
  Instructions(this.en, this.romanUrdu, this.urdu);

  factory Instructions.fromJson(Map<String, dynamic> j) =>
      Instructions(j['en'] ?? '', j['roman_urdu'] ?? '', j['urdu'] ?? '');

  Map<String, dynamic> toJson() => {'en': en, 'roman_urdu': romanUrdu, 'urdu': urdu};

  String of(Lang lang) => switch (lang) {
        Lang.en => en,
        Lang.romanUrdu => romanUrdu,
        Lang.urdu => urdu,
      };
}

class Medicine {
  final int id;
  final String rawText;
  String name;
  String generic;
  String purpose;
  final String strength;
  final String form;
  final String dose;
  final Schedule schedule;
  final String food;
  final int durationDays;
  final String dosingSource;
  bool matched;
  String confidence; // high | medium | low
  List<String> flags;
  final Instructions instructions;
  bool userChecked; // the user confirmed this item themselves

  Medicine({
    required this.id,
    required this.rawText,
    required this.name,
    required this.generic,
    required this.purpose,
    required this.strength,
    required this.form,
    required this.dose,
    required this.schedule,
    required this.food,
    required this.durationDays,
    required this.dosingSource,
    required this.matched,
    required this.confidence,
    required this.flags,
    required this.instructions,
    this.userChecked = false,
  });

  bool get needsReview => confidence != 'high' && !userChecked;

  factory Medicine.fromJson(Map<String, dynamic> j) => Medicine(
        id: j['id'] ?? 0,
        rawText: j['raw_text'] ?? '',
        name: j['name'] ?? '',
        generic: j['generic'] ?? '',
        purpose: j['purpose'] ?? '',
        strength: j['strength'] ?? '',
        form: j['form'] ?? 'unknown',
        dose: j['dose'] ?? '1',
        schedule: Schedule.fromJson(Map<String, dynamic>.from(j['schedule'] ?? {})),
        food: j['food'] ?? 'unknown',
        durationDays: j['duration_days'] ?? 0,
        dosingSource: j['dosing_source'] ?? 'none',
        matched: (j['match'] is Map) ? j['match']['matched'] == true : (j['matched'] == true),
        confidence: j['confidence'] ?? 'low',
        flags: List<String>.from(j['flags'] ?? const []),
        instructions: Instructions.fromJson(Map<String, dynamic>.from(j['instructions'] ?? {})),
        userChecked: j['user_checked'] == true,
      );

  Map<String, dynamic> toJson() => {
        'id': id,
        'raw_text': rawText,
        'name': name,
        'generic': generic,
        'purpose': purpose,
        'strength': strength,
        'form': form,
        'dose': dose,
        'schedule': schedule.toJson(),
        'food': food,
        'duration_days': durationDays,
        'dosing_source': dosingSource,
        'matched': matched,
        'confidence': confidence,
        'flags': flags,
        'instructions': instructions.toJson(),
        'user_checked': userChecked,
      };

  String get title => strength.isEmpty ? name : '$name $strength';
}

class ScanResult {
  final bool ok;
  final bool isPrescription;
  final List<Medicine> medicines;
  final bool needsReview;
  final String message;
  final String disclaimer;

  ScanResult({
    required this.ok,
    required this.isPrescription,
    required this.medicines,
    required this.needsReview,
    required this.message,
    required this.disclaimer,
  });

  factory ScanResult.fromJson(Map<String, dynamic> j) => ScanResult(
        ok: j['ok'] == true,
        isPrescription: j['is_prescription'] != false,
        medicines: (j['medicines'] as List? ?? [])
            .map((m) => Medicine.fromJson(Map<String, dynamic>.from(m)))
            .toList(),
        needsReview: j['needs_review'] == true,
        message: j['message'] ?? '',
        disclaimer: j['disclaimer'] ?? '',
      );
}

class SavedPrescription {
  final int id; // creation time in ms, also used for reminder ids
  final DateTime createdAt;
  final List<Medicine> medicines;
  bool remindersOn;

  SavedPrescription({
    required this.id,
    required this.createdAt,
    required this.medicines,
    this.remindersOn = false,
  });

  factory SavedPrescription.fromJson(Map<String, dynamic> j) => SavedPrescription(
        id: j['id'],
        createdAt: DateTime.parse(j['created_at']),
        medicines: (j['medicines'] as List)
            .map((m) => Medicine.fromJson(Map<String, dynamic>.from(m)))
            .toList(),
        remindersOn: j['reminders_on'] == true,
      );

  Map<String, dynamic> toJson() => {
        'id': id,
        'created_at': createdAt.toIso8601String(),
        'medicines': medicines.map((m) => m.toJson()).toList(),
        'reminders_on': remindersOn,
      };
}
