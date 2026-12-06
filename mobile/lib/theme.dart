import 'package:flutter/material.dart';

/// The app's look follows the web site: Hallmark's Vantage theme. A blue-black ground (or its light version), steel ink,
/// Geologica, hairlines instead of shadows, and one lime signal for "found": an answer backed by an AFAD document, the
/// primary action. The 112 red stays the emergency colour. Widgets read the active palette with `context.colors`.
@immutable
class DargPalette extends ThemeExtension<DargPalette> {
  const DargPalette({
    required this.background,
    required this.surface,
    required this.surfaceHigh,
    required this.rule,
    required this.border,
    required this.text,
    required this.textSoft,
    required this.muted,
    required this.accent,
    required this.accentFill,
    required this.accentFillHigh,
    required this.accentInk,
    required this.emergency,
    required this.emergencyFill,
    required this.emergencyInk,
    required this.afad,
    required this.web,
    required this.general,
    required this.pointLo,
    required this.pointMid,
    required this.pointHi,
  });

  final Color background; // the ground
  final Color surface; // one step up: wells, sheets, the drawer
  final Color surfaceHigh; // two steps up: the user's question, selected rows
  final Color rule; // hairlines between rows
  final Color border; // hairline frames
  final Color text;
  final Color textSoft; // running text
  final Color muted; // labels, captions, field edges
  final Color accent; // lime on the dark ground, a readable green on the light one: focus, toggles, "found"
  final Color accentFill; // lime fill of the primary button and the AFAD tag
  final Color accentFillHigh;
  final Color accentInk; // text on the lime fill
  final Color emergency; // red text and icons
  final Color emergencyFill; // the 112 button
  final Color emergencyInk; // text on the red fill
  final Color afad;
  final Color web;
  final Color general;
  final Color pointLo; // the point cloud, from low ground to high ground
  final Color pointMid;
  final Color pointHi;

  static const dark = DargPalette(
    background: Color(0xFF04090C),
    surface: Color(0xFF091015),
    surfaceHigh: Color(0xFF111A1F),
    rule: Color(0xFF20282C),
    border: Color(0xFF30393F),
    text: Color(0xFFEBEFF2),
    textSoft: Color(0xFFBDC6CA),
    muted: Color(0xFF89949A),
    accent: Color(0xFFBCF053),
    accentFill: Color(0xFFBCF053),
    accentFillHigh: Color(0xFFCCFC76),
    accentInk: Color(0xFF0F1703),
    emergency: Color(0xFFF47C70),
    emergencyFill: Color(0xFFB7191C),
    emergencyInk: Color(0xFFFEF6F5),
    afad: Color(0xFFBCF053),
    web: Color(0xFFBDC6CA),
    general: Color(0xFF89949A),
    pointLo: Color(0xFF3B5062),
    pointMid: Color(0xFF86A3B3),
    pointHi: Color(0xFFE4F6FA),
  );

  static const light = DargPalette(
    background: Color(0xFFF4F7F9),
    surface: Color(0xFFE9EDF0),
    surfaceHigh: Color(0xFFDCE2E6),
    rule: Color(0xFFD3D8DC),
    border: Color(0xFFB8BFC3),
    text: Color(0xFF10171C),
    textSoft: Color(0xFF31393E),
    muted: Color(0xFF5B656B),
    accent: Color(0xFF467900),
    accentFill: Color(0xFFBCF053),
    accentFillHigh: Color(0xFFB2E648),
    accentInk: Color(0xFF0F1703),
    emergency: Color(0xFFC2181D),
    emergencyFill: Color(0xFFB7191C),
    emergencyInk: Color(0xFFFEF6F5),
    afad: Color(0xFF467900),
    web: Color(0xFF31393E),
    general: Color(0xFF5B656B),
    pointLo: Color(0xFFB1C0CD),
    pointMid: Color(0xFF5E7583),
    pointHi: Color(0xFF0F222B),
  );

  @override
  DargPalette copyWith() => this;

  @override
  DargPalette lerp(ThemeExtension<DargPalette>? other, double t) {
    if (other is! DargPalette) return this;
    Color mix(Color a, Color b) => Color.lerp(a, b, t)!;
    return DargPalette(
      background: mix(background, other.background),
      surface: mix(surface, other.surface),
      surfaceHigh: mix(surfaceHigh, other.surfaceHigh),
      rule: mix(rule, other.rule),
      border: mix(border, other.border),
      text: mix(text, other.text),
      textSoft: mix(textSoft, other.textSoft),
      muted: mix(muted, other.muted),
      accent: mix(accent, other.accent),
      accentFill: mix(accentFill, other.accentFill),
      accentFillHigh: mix(accentFillHigh, other.accentFillHigh),
      accentInk: mix(accentInk, other.accentInk),
      emergency: mix(emergency, other.emergency),
      emergencyFill: mix(emergencyFill, other.emergencyFill),
      emergencyInk: mix(emergencyInk, other.emergencyInk),
      afad: mix(afad, other.afad),
      web: mix(web, other.web),
      general: mix(general, other.general),
      pointLo: mix(pointLo, other.pointLo),
      pointMid: mix(pointMid, other.pointMid),
      pointHi: mix(pointHi, other.pointHi),
    );
  }
}

extension DargColorsOf on BuildContext {
  DargPalette get colors => Theme.of(this).extension<DargPalette>()!;
}

/// Body face (Geologica, round corners) and display face (Geologica with its sharpened corners), bundled in
/// assets/fonts (SIL Open Font License).
const kBodyFont = 'Geologica';
const kDisplayFont = 'GeologicaDisplay';

/// Corner radius: Vantage keeps every box nearly square.
const kRadius = 4.0;

/// A head in the display face: light, tight, sharp-cornered.
TextStyle displayStyle(double size, {Color? color, FontWeight weight = FontWeight.w300, double height = 1.08}) =>
    TextStyle(
      fontFamily: kDisplayFont,
      fontSize: size,
      fontWeight: weight,
      letterSpacing: -0.03 * size,
      height: height,
      color: color,
    );

/// Numbers that line up (counts, sizes, times).
const tabularFigures = [FontFeature.tabularFigures()];

ThemeData buildTheme(Brightness brightness) {
  final dark = brightness == Brightness.dark;
  final c = dark ? DargPalette.dark : DargPalette.light;
  final scheme = ColorScheme(
    brightness: brightness,
    primary: c.accent,
    onPrimary: dark ? c.accentInk : c.background,
    secondary: c.accent,
    onSecondary: dark ? c.accentInk : c.background,
    surface: c.background,
    onSurface: c.text,
    onSurfaceVariant: c.muted,
    surfaceContainerLowest: c.background,
    surfaceContainerLow: c.surface,
    surfaceContainer: c.surface,
    surfaceContainerHigh: c.surface,
    surfaceContainerHighest: c.surfaceHigh,
    outline: c.border,
    outlineVariant: c.rule,
    error: c.emergency,
    onError: dark ? c.background : c.emergencyInk,
    inverseSurface: c.text,
    onInverseSurface: c.background,
  );
  final base = ThemeData(
    useMaterial3: true,
    brightness: brightness,
    colorScheme: scheme,
    fontFamily: kBodyFont,
    scaffoldBackgroundColor: c.background,
    extensions: [c],
  );
  final t = base.textTheme.apply(bodyColor: c.text, displayColor: c.text);
  TextStyle? display(TextStyle? s) =>
      s?.copyWith(fontFamily: kDisplayFont, fontWeight: FontWeight.w300, letterSpacing: -0.03 * (s.fontSize ?? 20));
  final textTheme = t.copyWith(
    displayLarge: display(t.displayLarge),
    displayMedium: display(t.displayMedium),
    displaySmall: display(t.displaySmall),
    headlineLarge: display(t.headlineLarge),
    headlineMedium: display(t.headlineMedium),
    headlineSmall: display(t.headlineSmall),
    titleLarge: display(t.titleLarge),
    titleMedium: t.titleMedium?.copyWith(fontWeight: FontWeight.w400),
    titleSmall: t.titleSmall?.copyWith(fontWeight: FontWeight.w400),
    bodyLarge: t.bodyLarge?.copyWith(fontWeight: FontWeight.w300, height: 1.5),
    bodyMedium: t.bodyMedium?.copyWith(fontWeight: FontWeight.w300, height: 1.45),
    bodySmall: t.bodySmall?.copyWith(fontWeight: FontWeight.w300, color: c.muted),
    labelLarge: t.labelLarge?.copyWith(fontWeight: FontWeight.w400),
  );
  final pill = WidgetStatePropertyAll<OutlinedBorder>(const StadiumBorder());
  final square = RoundedRectangleBorder(borderRadius: BorderRadius.circular(kRadius));
  OutlineInputBorder field(Color color, [double width = 1]) => OutlineInputBorder(
    borderRadius: BorderRadius.circular(kRadius),
    borderSide: BorderSide(color: color, width: width),
  );

  return base.copyWith(
    textTheme: textTheme,
    appBarTheme: AppBarTheme(
      backgroundColor: c.background,
      foregroundColor: c.text,
      elevation: 0,
      scrolledUnderElevation: 0,
      centerTitle: false,
      titleTextStyle: displayStyle(21, color: c.text, weight: FontWeight.w400),
      iconTheme: IconThemeData(color: c.textSoft),
      actionsIconTheme: IconThemeData(color: c.textSoft),
      shape: Border(bottom: BorderSide(color: c.rule)),
    ),
    iconTheme: IconThemeData(color: c.textSoft),
    dividerColor: c.rule,
    dividerTheme: DividerThemeData(color: c.rule, thickness: 1, space: 1),
    filledButtonTheme: FilledButtonThemeData(
      style: ButtonStyle(
        backgroundColor: WidgetStateProperty.resolveWith(
          (s) => s.contains(WidgetState.disabled)
              ? c.surfaceHigh
              : (s.contains(WidgetState.hovered) ? c.accentFillHigh : c.accentFill),
        ),
        foregroundColor: WidgetStateProperty.resolveWith(
          (s) => s.contains(WidgetState.disabled) ? c.muted : c.accentInk,
        ),
        minimumSize: const WidgetStatePropertyAll(Size(0, 48)),
        padding: const WidgetStatePropertyAll(EdgeInsets.symmetric(horizontal: 24)),
        shape: pill,
        elevation: const WidgetStatePropertyAll(0),
        textStyle: const WidgetStatePropertyAll(
          TextStyle(fontFamily: kBodyFont, fontSize: 16, fontWeight: FontWeight.w400),
        ),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: ButtonStyle(
        foregroundColor: WidgetStatePropertyAll(c.text),
        side: WidgetStateProperty.resolveWith(
          (s) => BorderSide(color: s.contains(WidgetState.disabled) ? c.rule : c.border),
        ),
        minimumSize: const WidgetStatePropertyAll(Size(0, 48)),
        padding: const WidgetStatePropertyAll(EdgeInsets.symmetric(horizontal: 22)),
        shape: pill,
        textStyle: const WidgetStatePropertyAll(
          TextStyle(fontFamily: kBodyFont, fontSize: 16, fontWeight: FontWeight.w400),
        ),
      ),
    ),
    textButtonTheme: TextButtonThemeData(
      style: ButtonStyle(
        foregroundColor: WidgetStatePropertyAll(c.text),
        shape: pill,
        textStyle: const WidgetStatePropertyAll(
          TextStyle(fontFamily: kBodyFont, fontSize: 15, fontWeight: FontWeight.w400),
        ),
      ),
    ),
    iconButtonTheme: IconButtonThemeData(style: ButtonStyle(foregroundColor: WidgetStatePropertyAll(c.textSoft))),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: c.surface,
      border: field(c.muted),
      enabledBorder: field(c.muted),
      focusedBorder: field(c.accent, 1.5),
      errorBorder: field(c.emergency),
      focusedErrorBorder: field(c.emergency, 1.5),
      disabledBorder: field(c.rule),
      labelStyle: TextStyle(color: c.muted, fontWeight: FontWeight.w300),
      floatingLabelStyle: TextStyle(color: c.textSoft),
      hintStyle: TextStyle(color: c.muted, fontWeight: FontWeight.w300),
      helperStyle: TextStyle(color: c.muted),
      prefixIconColor: c.muted,
      suffixIconColor: c.muted,
    ),
    textSelectionTheme: TextSelectionThemeData(
      cursorColor: c.accent,
      selectionColor: c.accentFill.withValues(alpha: 0.35),
      selectionHandleColor: c.accent,
    ),
    listTileTheme: ListTileThemeData(
      iconColor: c.textSoft,
      textColor: c.text,
      selectedColor: c.text,
      selectedTileColor: c.surfaceHigh,
      titleTextStyle: TextStyle(fontFamily: kBodyFont, fontSize: 16, fontWeight: FontWeight.w400, color: c.text),
      subtitleTextStyle: TextStyle(fontFamily: kBodyFont, fontSize: 13, fontWeight: FontWeight.w300, color: c.muted),
      contentPadding: const EdgeInsets.symmetric(horizontal: 20),
    ),
    switchTheme: SwitchThemeData(
      thumbColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? c.accentInk : c.muted),
      trackColor: WidgetStateProperty.resolveWith(
        (s) => s.contains(WidgetState.selected) ? c.accentFill : c.surfaceHigh,
      ),
      trackOutlineColor: WidgetStateProperty.resolveWith(
        (s) => s.contains(WidgetState.selected) ? c.accentFill : c.border,
      ),
    ),
    checkboxTheme: CheckboxThemeData(
      fillColor: WidgetStateProperty.resolveWith(
        (s) => s.contains(WidgetState.selected) ? c.accentFill : Colors.transparent,
      ),
      checkColor: WidgetStatePropertyAll(c.accentInk),
      side: BorderSide(color: c.muted),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(2)),
    ),
    radioTheme: RadioThemeData(
      fillColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? c.accent : c.muted),
    ),
    tabBarTheme: TabBarThemeData(
      labelColor: c.text,
      unselectedLabelColor: c.muted,
      indicatorColor: c.accent,
      indicatorSize: TabBarIndicatorSize.label,
      dividerColor: c.rule,
      labelStyle: const TextStyle(fontFamily: kBodyFont, fontSize: 15, fontWeight: FontWeight.w400),
      unselectedLabelStyle: const TextStyle(fontFamily: kBodyFont, fontSize: 15, fontWeight: FontWeight.w300),
    ),
    chipTheme: ChipThemeData(
      backgroundColor: Colors.transparent,
      side: BorderSide(color: c.border),
      shape: const StadiumBorder(),
      labelStyle: TextStyle(fontFamily: kBodyFont, color: c.textSoft, fontSize: 14, fontWeight: FontWeight.w300),
      iconTheme: IconThemeData(color: c.muted, size: 16),
    ),
    cardTheme: CardThemeData(
      color: c.surface,
      elevation: 0,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(kRadius),
        side: BorderSide(color: c.rule),
      ),
    ),
    drawerTheme: DrawerThemeData(
      backgroundColor: c.background,
      shape: Border(right: BorderSide(color: c.rule)),
      endShape: Border(left: BorderSide(color: c.rule)),
    ),
    dialogTheme: DialogThemeData(
      backgroundColor: c.surface,
      shape: square,
      titleTextStyle: displayStyle(22, color: c.text),
      contentTextStyle: TextStyle(fontFamily: kBodyFont, fontSize: 15, fontWeight: FontWeight.w300, color: c.textSoft),
    ),
    bottomSheetTheme: BottomSheetThemeData(
      backgroundColor: c.surface,
      dragHandleColor: c.border,
      shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(kRadius))),
    ),
    snackBarTheme: SnackBarThemeData(
      backgroundColor: c.surfaceHigh,
      contentTextStyle: TextStyle(fontFamily: kBodyFont, color: c.text, fontWeight: FontWeight.w300),
      actionTextColor: c.accent,
      behavior: SnackBarBehavior.floating,
      shape: square,
    ),
    progressIndicatorTheme: ProgressIndicatorThemeData(
      color: c.accent,
      linearTrackColor: c.surfaceHigh,
      circularTrackColor: Colors.transparent,
    ),
    tooltipTheme: TooltipThemeData(
      decoration: BoxDecoration(color: c.surfaceHigh, borderRadius: BorderRadius.circular(kRadius)),
      textStyle: TextStyle(fontFamily: kBodyFont, color: c.text, fontSize: 13),
    ),
    popupMenuTheme: PopupMenuThemeData(color: c.surface, shape: square),
    floatingActionButtonTheme: FloatingActionButtonThemeData(
      backgroundColor: c.accentFill,
      foregroundColor: c.accentInk,
      elevation: 0,
      focusElevation: 0,
      hoverElevation: 0,
      highlightElevation: 0,
      shape: const StadiumBorder(),
    ),
    expansionTileTheme: ExpansionTileThemeData(
      iconColor: c.textSoft,
      collapsedIconColor: c.muted,
      textColor: c.text,
      collapsedTextColor: c.text,
    ),
  );
}
