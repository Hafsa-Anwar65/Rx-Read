import 'package:flutter/material.dart';
import 'package:flutter_tts/flutter_tts.dart';

import 'models.dart';

class LangToggle extends StatelessWidget {
  final Lang value;
  final ValueChanged<Lang> onChanged;
  const LangToggle({super.key, required this.value, required this.onChanged});

  @override
  Widget build(BuildContext context) => SegmentedButton<Lang>(
        segments: [for (final l in Lang.values) ButtonSegment(value: l, label: Text(l.label))],
        selected: {value},
        showSelectedIcon: false,
        onSelectionChanged: (s) => onChanged(s.first),
      );
}

/// Shows text right-to-left when it is Urdu script.
class LangText extends StatelessWidget {
  final String text;
  final Lang lang;
  final TextStyle? style;
  const LangText(this.text, this.lang, {super.key, this.style});

  @override
  Widget build(BuildContext context) => Directionality(
        textDirection: lang == Lang.urdu ? TextDirection.rtl : TextDirection.ltr,
        child: SizedBox(
          width: double.infinity,
          child: Text(
            text,
            style: (style ?? const TextStyle()).copyWith(
              fontSize: lang == Lang.urdu ? (style?.fontSize ?? 16) + 3 : style?.fontSize,
              height: lang == Lang.urdu ? 1.7 : style?.height,
            ),
          ),
        ),
      );
}

class ConfidenceBadge extends StatelessWidget {
  final Medicine m;
  const ConfidenceBadge(this.m, {super.key});

  @override
  Widget build(BuildContext context) {
    final (label, color, icon) = m.userChecked
        ? ('Checked by you', Colors.blue, Icons.how_to_reg)
        : switch (m.confidence) {
            'high' => ('Verified', Colors.green, Icons.verified),
            'medium' => ('Please check', Colors.orange, Icons.error_outline),
            _ => ('Confirm with pharmacist', Colors.red, Icons.warning_amber),
          };
    return Chip(
      avatar: Icon(icon, color: color, size: 18),
      label: Text(label, style: TextStyle(color: color.shade800, fontWeight: FontWeight.w600)),
      backgroundColor: color.withValues(alpha: 0.1),
      side: BorderSide(color: color.withValues(alpha: 0.4)),
      visualDensity: VisualDensity.compact,
    );
  }
}

class Speaker {
  static final _tts = FlutterTts();

  static Future<void> say(Medicine m, Lang lang) async {
    await _tts.stop();
    if (lang == Lang.urdu) {
      final ok = await _tts.isLanguageAvailable('ur-PK');
      if (ok == true) {
        await _tts.setLanguage('ur-PK');
        await _tts.speak('${m.name}. ${m.instructions.urdu}');
        return;
      }
    }
    await _tts.setLanguage('en-US');
    final text = lang == Lang.romanUrdu ? m.instructions.romanUrdu : m.instructions.en;
    await _tts.speak('${m.name}. $text');
  }
}
