import 'package:flutter/material.dart';

/// Arena Graphite & Hardwood Orange editorial broadcast theme
/// aligned with `renderer_9x16.py` and `web_preview/index.html`.
class BroadcastColors {
  BroadcastColors._();

  // Warm obsidian canvas & elevated graphite surfaces
  static const Color bgBase = Color(0xFF0D0E11);
  static const Color bgVideo = Color(0xFF090A0D);
  static const Color bgHeader = Color(0xFF14161B);
  static const Color surfacePanel = Color(0xFF14161B);
  static const Color surfaceCard = Color(0xFF1C1F26);
  static const Color surfaceCardAlt = Color(0xFF232730);
  static const Color courtFloor = Color(0xFF161920);
  static const Color courtPaint = Color(0xFF1E222B);
  static const Color courtLine = Color(0xFFE2E6EE);

  // 1px editorial hairlines
  static const Color borderSubtle = Color(0xFF262A33);
  static const Color borderBright = Color(0xFF343A47);

  // High-contrast ink (>= 4.5:1 WCAG AA on #0D0E11 and #14161B)
  static const Color textPrimary = Color(0xFFF6F7F9);
  static const Color textSecondary = Color(0xFF9AA1AE);
  static const Color textMuted = Color(0xFF7B8291);

  // Deliberate Hardwood Basketball Orange primary accent
  static const Color accentOrange = Color(0xFFEA580C);
  static const Color accentGold = Color(0xFFFB923C);

  // Earned semantic event tints only
  static const Color accentCyan = Color(0xFF38BDF8);
  static const Color accentEmerald = Color(0xFF34D399);
  static const Color accentCoral = Color(0xFFF43F5E);
  static const Color accentViolet = Color(0xFFA78BFA);

  static Color parseHex(String hex, {Color fallback = accentGold}) {
    final cleaned = hex.trim().replaceFirst('#', '');
    try {
      if (cleaned.length == 6) {
        return Color(int.parse('FF$cleaned', radix: 16));
      }
      if (cleaned.length == 3) {
        final expanded = cleaned.split('').map((c) => '$c$c').join();
        return Color(int.parse('FF$expanded', radix: 16));
      }
      if (cleaned.length == 8) {
        return Color(int.parse(cleaned, radix: 16));
      }
    } catch (_) {
      // Fallback color
    }
    return fallback;
  }

  static String cameraAngleLabel(String angle) {
    switch (angle.toLowerCase()) {
      case 'left':
        return '左侧斜拍';
      case 'right':
        return '右侧斜拍';
      default:
        return '正面中轴';
    }
  }

  static String scoringRuleLabel(String rule) {
    if (rule == '2_3_fiba') {
      return '2/3分制';
    }
    return '1/2分制';
  }

  static ({String label, Color color}) ballStateStyle(String state) {
    switch (state.toUpperCase()) {
      case 'POSSESSION':
        return (label: '持球进攻', color: textPrimary);
      case 'PASS':
        return (label: '传球飞行', color: accentEmerald);
      case 'SHOT':
        return (label: '投篮出手', color: accentGold);
      case 'RIM':
        return (label: '篮筐对抗', color: accentOrange);
      case 'REBOUND_CONTEST':
        return (label: '篮板争抢', color: accentCyan);
      case 'LOOSE':
        return (label: '自由活球', color: textSecondary);
      default:
        return (label: '比赛进行', color: textSecondary);
    }
  }

  static String formatMmSs(double sec) {
    final total = sec.isFinite && sec > 0 ? sec.floor() : 0;
    final mins = total ~/ 60;
    final rem = total % 60;
    return '${mins.toString().padLeft(2, '0')}:${rem.toString().padLeft(2, '0')}';
  }
}

ThemeData buildBroadcastTheme() {
  const colorScheme = ColorScheme.dark(
    primary: BroadcastColors.accentOrange,
    secondary: BroadcastColors.accentGold,
    surface: BroadcastColors.surfacePanel,
    error: BroadcastColors.accentCoral,
    onPrimary: BroadcastColors.textPrimary,
    onSecondary: BroadcastColors.bgBase,
    onSurface: BroadcastColors.textPrimary,
  );

  return ThemeData(
    useMaterial3: true,
    brightness: Brightness.dark,
    colorScheme: colorScheme,
    scaffoldBackgroundColor: BroadcastColors.bgBase,
    cardColor: BroadcastColors.surfacePanel,
    dividerColor: BroadcastColors.borderSubtle,
    appBarTheme: const AppBarTheme(
      backgroundColor: BroadcastColors.bgBase,
      foregroundColor: BroadcastColors.textPrimary,
      elevation: 0,
      scrolledUnderElevation: 0,
      centerTitle: false,
      titleTextStyle: TextStyle(
        color: BroadcastColors.textPrimary,
        fontSize: 18,
        fontWeight: FontWeight.w800,
        letterSpacing: -0.3,
      ),
    ),
    dividerTheme: const DividerThemeData(
      color: BroadcastColors.borderSubtle,
      thickness: 1,
      space: 1,
    ),
    elevatedButtonTheme: ElevatedButtonThemeData(
      style: ElevatedButton.styleFrom(
        backgroundColor: BroadcastColors.accentOrange,
        foregroundColor: BroadcastColors.textPrimary,
        elevation: 0,
        textStyle: const TextStyle(fontSize: 14, fontWeight: FontWeight.w700),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        foregroundColor: BroadcastColors.textPrimary,
        side: const BorderSide(color: BroadcastColors.borderBright, width: 1),
        textStyle: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
      ),
    ),
    segmentedButtonTheme: SegmentedButtonThemeData(
      style: ButtonStyle(
        backgroundColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) {
            return BroadcastColors.surfaceCard;
          }
          return BroadcastColors.bgBase;
        }),
        foregroundColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) {
            return BroadcastColors.accentGold;
          }
          return BroadcastColors.textSecondary;
        }),
        side: const WidgetStatePropertyAll(
          BorderSide(color: BroadcastColors.borderSubtle, width: 1),
        ),
        shape: WidgetStatePropertyAll(
          RoundedRectangleBorder(borderRadius: BorderRadius.circular(7)),
        ),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: BroadcastColors.surfaceCard,
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(8),
        borderSide: const BorderSide(color: BroadcastColors.borderSubtle),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(8),
        borderSide: const BorderSide(color: BroadcastColors.borderSubtle),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(8),
        borderSide: const BorderSide(color: BroadcastColors.accentOrange, width: 1.4),
      ),
    ),
  );
}
