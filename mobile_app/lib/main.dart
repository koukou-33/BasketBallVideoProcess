import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import 'screens/home_screen.dart';
import 'services/api_client.dart';
import 'theme/broadcast_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const BasketballVideoMakerApp());
}

/// Root Flutter 3.x application for BasketballVideoMaker (Dark Broadcast Theme, Chinese UI).
class BasketballVideoMakerApp extends StatelessWidget {
  const BasketballVideoMakerApp({super.key});

  @override
  Widget build(BuildContext context) {
    return ChangeNotifierProvider<ApiClient>(
      create: (_) => ApiClient(initialBaseUrl: 'http://192.168.1.100:8000'),
      child: MaterialApp(
        title: '野球 AI 战术剪辑',
        debugShowCheckedModeBanner: false,
        theme: buildBroadcastTheme(),
        home: const HomeScreen(),
      ),
    );
  }
}
