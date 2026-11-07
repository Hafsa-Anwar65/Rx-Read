import 'package:flutter/material.dart';

import 'screens/home_screen.dart';
import 'services/reminders.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await Reminders.init();
  runApp(const RxReadApp());
}

class RxReadApp extends StatelessWidget {
  const RxReadApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'RxRead',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          colorSchemeSeed: const Color(0xFF0F766E),
          useMaterial3: true,
          textTheme: const TextTheme(bodyLarge: TextStyle(fontSize: 17), bodyMedium: TextStyle(fontSize: 16)),
        ),
        home: const HomeScreen(),
      );
}
