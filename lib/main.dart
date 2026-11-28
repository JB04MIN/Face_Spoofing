import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

// ============================================================
// 설정
// ============================================================

const Color appBlue = Color(0xFF0046FF);

// 사용자 확인 IPv4 유지
const String serverBaseUrl = 'http://192.168.0.100:8000';

// 시연 전용. 실제 인증용으로 사용하지 마세요.
const String demoPassword = '123456';

// 학습 당시 OpenCV에서 좌우 반전하여 저장했으므로 사용.
// 실제 휴대폰/서버 입력을 확인하여 일치 여부를 점검하세요.
const bool mirrorUpload = true;

// 회전 방향 표시와 ML Kit yaw 부호 연결.
// 기기 및 이미지 반전 처리에 따라 실제 동작을 반드시 확인하세요.
// 왼쪽으로 돌렸는데 진행되지 않고 오른쪽으로 돌리면 진행될 경우 반전.
const bool leftTurnUsesPositiveYaw = true;

const double requiredYawDegrees = 15.0;

const double presenceThreshold = 0.70;

// 후보 임계값: 현재 선택한 모델로 별도 검증 필요
const double mainRealThreshold = 0.85;

// Print / Replay는 별도 분기 기준
const double mainAttackThreshold = 0.55;

const double challengeRealThreshold = 0.75;

// 추가 확인 구간에서 Real 조건을 만족한 표본 비율
const double challengeRequiredRatio = 0.80;

const int minimumSamples = 4;
const Duration stableDuration = Duration(seconds: 2);
const Duration maximumSampleGap = Duration(seconds: 4);
const Duration requestTimeout = Duration(seconds: 10);
const Duration stageTimeout = Duration(seconds: 25);
const Duration turnStepTimeout = Duration(seconds: 20);

// 촬영 당시 깜빡임에 가까운 밝음/어두움 상태 전환 간격.
// 이 구현도 단일 이미지 분류이며 시간적 반응 검증은 아님.
const Duration blinkInterval = Duration(milliseconds: 303);

List<CameraDescription> camerasList = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  // await SystemChrome.setPreferredOrientations([
  //   DeviceOrientation.portraitUp,
  // ]);

  try {
    camerasList = await availableCameras();
  } catch (e) {
    debugPrint('카메라 조회 실패: $e');
  }

  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: '얼굴 위변조 탐지 시연',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: appBlue),
        useMaterial3: true,
        scaffoldBackgroundColor: const Color(0xFFF6F8FC),
      ),
      home: const StartScreen(),
    );
  }
}

// ============================================================
// 단계 / 서버 응답
// ============================================================

enum AuthStage {
  presence,
  main,
  flash,
  blinking,
  rotate,
  success,
  locked,
}

extension StageInfo on AuthStage {
  String get apiName {
    switch (this) {
      case AuthStage.presence:
        return 'stage1';
      case AuthStage.main:
        return 'stage2';
      case AuthStage.flash:
        return 'stage3_flash';
      case AuthStage.blinking:
        return 'stage3_blinking';
      case AuthStage.rotate:
        return 'stage3_rotate';
      case AuthStage.success:
      case AuthStage.locked:
        throw StateError('완료 단계에는 추론 요청을 보내지 않습니다.');
    }
  }

  String get title {
    switch (this) {
      case AuthStage.presence:
        return '1. 얼굴 존재 확인';
      case AuthStage.main:
        return '2. 메인 위변조 판별';
      case AuthStage.flash:
        return '3. 고정 화면 플래시';
      case AuthStage.blinking:
        return '4. 화면 깜빡임 확인';
      case AuthStage.rotate:
        return '3. 얼굴 회전 확인';
      case AuthStage.success:
        return '확인 완료';
      case AuthStage.locked:
        return '추가 인증 필요';
    }
  }
}

class Prediction {
  const Prediction({
    required this.stage,
    required this.label,
    required this.scores,
  });

  final String stage;
  final String label;
  final Map<String, double> scores;

  double score(String name) => scores[name] ?? 0;

  double get confidence => score(label);

  bool get validReal =>
      label == 'Real' && score('Real') >= challengeRealThreshold;
}

class ApiService {
  static Future<Prediction> predict({
    required AuthStage stage,
    required List<int> bytes,
  }) async {
    final client = http.Client();

    try {
      // timeout 범위에 응답 본문 수신까지 포함
      return await (() async {
        final request = http.MultipartRequest(
          'POST',
          Uri.parse('$serverBaseUrl/predict'),
        )
          ..fields['stage'] = stage.apiName
          ..files.add(
            http.MultipartFile.fromBytes(
              'file',
              bytes,
              filename: 'frame.jpg',
            ),
          );

        final streamed = await client.send(request);
        final response = await http.Response.fromStream(streamed);

        if (response.statusCode != 200) {
          throw Exception(
            'HTTP ${response.statusCode}: ${response.body}',
          );
        }

        final decoded = jsonDecode(response.body);

        if (decoded is! Map<String, dynamic>) {
          throw const FormatException('잘못된 서버 응답 형식');
        }

        if (decoded['stage'] != stage.apiName) {
          throw const FormatException('요청/응답 stage 불일치');
        }

        final rawScores = decoded['all_scores'];

        if (rawScores is! Map) {
          throw const FormatException('all_scores가 없습니다.');
        }

        final scores = <String, double>{};

        for (final entry in rawScores.entries) {
          final value = entry.value;

          if (value is! num || !value.toDouble().isFinite) {
            throw const FormatException('잘못된 모델 점수');
          }

          scores[entry.key.toString()] = value.toDouble();
        }

        final label = decoded['predicted_label']?.toString() ?? '';

        final expected = switch (stage) {
          AuthStage.presence => {'Face_Not_Present', 'Face_Present'},
          AuthStage.main => {'Close', 'Far', 'Print', 'Real', 'Replay'},
          AuthStage.rotate => {'Print', 'Real'},
          AuthStage.flash || AuthStage.blinking => {'Real', 'Replay'},
          _ => <String>{},
        };

        if (!expected.every(scores.containsKey) ||
            !expected.contains(label)) {
          throw FormatException(
            '현재 모델 라벨과 앱이 일치하지 않습니다: $label / $scores',
          );
        }

        return Prediction(
          stage: stage.apiName,
          label: label,
          scores: scores,
        );
      })().timeout(requestTimeout);
    } finally {
      client.close();
    }
  }
}

// ============================================================
// 인증 흐름
// ============================================================

class AuthFlow extends ChangeNotifier {
  AuthStage stage = AuthStage.presence;

  // 요청 중 단계 전환/초기화가 일어나면 이전 응답 무시
  int revision = 0;

  Prediction? latest;
  String message = '정면 얼굴을 가이드 안에 맞춰 주세요';
  String lockReason = '';
  double progress = 0;

  DateTime stageEnteredAt = DateTime.now();
  DateTime? _lastCaptureAt;

  String? _stableKey;
  DateTime? _stableStart;
  int _stableCount = 0;

  DateTime? _windowStart;
  int _windowCount = 0;
  int _realCount = 0;

  int turnRound = 1;
  int turnIndex = 0;
  List<String> turnDirections = ['왼쪽', '오른쪽'];

  int _completedTurnSamples = 0;
  int _completedTurnRealSamples = 0;

  bool get finished =>
      stage == AuthStage.success || stage == AuthStage.locked;

  bool get illuminated =>
      stage == AuthStage.flash || stage == AuthStage.blinking;

  String get requestedDirection => turnDirections[turnIndex];

  void reset() {
    latest = null;
    lockReason = '';
    _enter(AuthStage.presence);
    message = '정면 얼굴을 가이드 안에 맞춰 주세요';
    notifyListeners();
  }

  void _clearCounters() {
    _stableKey = null;
    _stableStart = null;
    _stableCount = 0;
    _windowStart = null;
    _windowCount = 0;
    _realCount = 0;
    _lastCaptureAt = null;
    progress = 0;
  }

  void _enter(AuthStage next) {
    stage = next;
    revision++;
    stageEnteredAt = DateTime.now();
    latest = null;
    _clearCounters();
  }

  bool _stable(String key, DateTime capturedAt) {
    if (_stableKey != key) {
      _stableKey = key;
      _stableStart = capturedAt;
      _stableCount = 0;
    }

    _stableCount++;

    final elapsed = capturedAt.difference(_stableStart!);
    progress = min(
      elapsed.inMilliseconds / stableDuration.inMilliseconds,
      _stableCount / minimumSamples,
    ).clamp(0.0, 1.0).toDouble();

    return elapsed >= stableDuration &&
        _stableCount >= minimumSamples;
  }

  bool _collectWindow(Prediction prediction, DateTime capturedAt) {
    _windowStart ??= capturedAt;
    _windowCount++;

    if (prediction.validReal) {
      _realCount++;
    }

    final elapsed = capturedAt.difference(_windowStart!);

    progress = min(
      elapsed.inMilliseconds / stableDuration.inMilliseconds,
      _windowCount / minimumSamples,
    ).clamp(0.0, 1.0).toDouble();

    return elapsed >= stableDuration &&
        _windowCount >= minimumSamples;
  }

  void invalidFace() {
    if (finished) return;

    _clearCounters();
    message = '가이드 안에 얼굴 한 명만 보이도록 맞춰 주세요';
    notifyListeners();
  }

  void networkError() {
    if (finished) return;

    // 네트워크 오류를 Real/Replay 판정으로 취급하지 않음.
    // 끊어진 구간을 유지 시간으로 계산하지 않음.
    _clearCounters();
    message = '통신이 중단되었습니다. 연결 후 검사를 다시 진행합니다';
    notifyListeners();
  }

  void tick() {
    if (finished) return;

    final now = DateTime.now();

    // 앱이 플래시를 표시한 직후 촬영하지 않도록 짧은 안정화 시간
    if (stage == AuthStage.rotate) {
      if (now.difference(stageEnteredAt) > turnStepTimeout) {
        lock('회전 방향 확인 시간이 초과됐습니다.');
      }
    } else if (now.difference(stageEnteredAt) > stageTimeout) {
      lock('검사 시간이 초과됐습니다. 재시도하거나 비밀번호를 사용하세요.');
    }
  }

  bool get readyToCapture {
    if (!illuminated) return true;

    return DateTime.now().difference(stageEnteredAt) >=
        const Duration(milliseconds: 800);
  }

  void accept(
      Prediction prediction,
      DateTime capturedAt, {
        double? yaw,
      }) {
    if (finished) return;

    if (_lastCaptureAt != null &&
        capturedAt.difference(_lastCaptureAt!) > maximumSampleGap) {
      _clearCounters();
    }

    _lastCaptureAt = capturedAt;
    latest = prediction;

    switch (stage) {
      case AuthStage.presence:
        final present = prediction.label == 'Face_Present' &&
            prediction.score('Face_Present') >= presenceThreshold;

        if (!present) {
          _clearCounters();
          message = '인증할 얼굴이 충분히 보이지 않습니다';
        } else {
          message = '얼굴 확인 중입니다. 정면을 유지해 주세요';

          if (_stable('present', capturedAt)) {
            _enter(AuthStage.main);
            message = '메인 위변조 판별 중입니다';
          }
        }
        break;

      case AuthStage.main:
        _handleMain(prediction, capturedAt);
        break;

      case AuthStage.flash:
      case AuthStage.blinking:
        _handleLighting(prediction, capturedAt);
        break;

      case AuthStage.rotate:
        _handleTurn(prediction, capturedAt, yaw);
        break;

      case AuthStage.success:
      case AuthStage.locked:
        break;
    }

    notifyListeners();
  }

  void _handleMain(Prediction p, DateTime capturedAt) {
    if (p.label == 'Close' || p.label == 'Far') {
      _clearCounters();
      message = p.label == 'Close'
          ? '얼굴이 너무 가깝습니다. 조금 뒤로 이동해 주세요'
          : '얼굴이 너무 멉니다. 조금 가까이 와 주세요';
      return;
    }

    String key;

    if (p.label == 'Real') {
      key = p.score('Real') >= mainRealThreshold
          ? 'high_real'
          : 'uncertain_real';
    } else if ((p.label == 'Print' || p.label == 'Replay') &&
        p.confidence >= mainAttackThreshold) {
      key = p.label;
    } else {
      _clearCounters();
      message = '판별이 불확실합니다. 정면과 조명을 조정해 주세요';
      return;
    }

    message = switch (key) {
      'high_real' => 'Real 후보를 확인하고 있습니다',
      'uncertain_real' => 'Real 점수가 낮아 추가 확인을 준비합니다',
      'Print' => 'Print 의심 상태를 확인하고 있습니다',
      _ => 'Replay 의심 상태를 확인하고 있습니다',
    };

    if (!_stable(key, capturedAt)) return;

    if (key == 'high_real') {
      succeed();
    } else if (key == 'Print') {
      _startTurnRound(1);
    } else {
      _enter(AuthStage.flash);
      message = '고정 화면 플래시로 추가 확인합니다';
    }
  }

  void _handleLighting(Prediction p, DateTime capturedAt) {
    message = stage == AuthStage.flash
        ? '고정 화면 조명 아래에서 확인 중입니다'
        : '화면 조명을 깜빡이며 확인 중입니다';

    if (!_collectWindow(p, capturedAt)) return;

    final accepted = _realCount / _windowCount >=
        challengeRequiredRatio;

    if (accepted) {
      succeed();
    } else if (stage == AuthStage.flash) {
      _enter(AuthStage.blinking);
      message = '고정 플래시에서 확인하지 못해 깜빡임으로 재확인합니다';
    } else {
      lock('화면 조명 추가 확인에서 Real 조건을 충족하지 못했습니다.');
    }
  }

  void _startTurnRound(int round) {
    turnRound = round;
    turnIndex = 0;
    _completedTurnSamples = 0;
    _completedTurnRealSamples = 0;

    if (round == 1) {
      turnDirections = ['왼쪽', '오른쪽'];
    } else {
      turnDirections = Random().nextBool()
          ? ['왼쪽', '오른쪽']
          : ['오른쪽', '왼쪽'];
    }

    _enter(AuthStage.rotate);
    message = '$turnRound차: $requestedDirection으로 천천히 돌려 주세요';
  }

  void _handleTurn(
      Prediction p,
      DateTime capturedAt,
      double? yaw,
      ) {
    if (yaw == null) {
      _clearCounters();
      message = '회전 자세를 읽지 못했습니다. 얼굴이 보이게 해 주세요';
      return;
    }

    final left = leftTurnUsesPositiveYaw
        ? yaw >= requiredYawDegrees
        : yaw <= -requiredYawDegrees;

    final right = leftTurnUsesPositiveYaw
        ? yaw <= -requiredYawDegrees
        : yaw >= requiredYawDegrees;

    final correct = requestedDirection == '왼쪽' ? left : right;

    message =
    '$turnRound차: $requestedDirection으로 돌려 유지해 주세요 '
        '(yaw ${yaw.toStringAsFixed(1)}°)';

    if (!correct) {
      _clearCounters();
      return;
    }

    if (!_collectWindow(p, capturedAt)) return;

    _completedTurnSamples += _windowCount;
    _completedTurnRealSamples += _realCount;

    if (turnIndex == 0) {
      turnIndex = 1;

      // 다음 방향은 이전 요청과 구분
      revision++;
      stageEnteredAt = DateTime.now();
      _clearCounters();

      message = '이제 $requestedDirection으로 돌려 유지해 주세요';
      return;
    }

    final accepted =
        _completedTurnRealSamples / _completedTurnSamples >=
            challengeRequiredRatio;

    if (accepted) {
      succeed();
    } else if (turnRound == 1) {
      _startTurnRound(2);
    } else {
      lock('두 차례 회전 확인에서 Real 조건을 충족하지 못했습니다.');
    }
  }

  void succeed() {
    _enter(AuthStage.success);
    progress = 1;
    message = '라이브니스 시연 확인 완료';
  }

  void lock(String reason) {
    _enter(AuthStage.locked);
    lockReason = reason;
    message = '추가 인증이 필요합니다';
    notifyListeners();
  }
}

// ============================================================
// 시작 화면
// ============================================================

class StartScreen extends StatelessWidget {
  const StartScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('얼굴 위변조 탐지 시연')),
      body: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const SizedBox(height: 28),
            const Icon(Icons.face, size: 90, color: appBlue),
            const SizedBox(height: 24),
            const Text(
              '얼굴 확인을 시작합니다',
              style: TextStyle(fontSize: 26, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 16),
            const Text(
              '얼굴 존재 → 메인 판별 → 후속조치 순으로 진행.\n\n'
                  '회전 방향은 별도의 얼굴 자세 추정으로 확인합니다.\n\n'

                  '본 앱은 동일인 확인이나 실제 금용 인증은 제공하지 않는 '
                  '프로젝트 개발,발표용 프로토타입입니다.'
                  ,
              style: TextStyle(height: 1.6),
            ),
            const Spacer(),
            SizedBox(
              width: double.infinity,
              height: 54,
              child: FilledButton(
                onPressed: () {
                  Navigator.push(
                    context,
                    MaterialPageRoute<void>(
                      builder: (_) => const AuthCameraScreen(),
                    ),
                  );
                },
                child: const Text('얼굴 인증 시작'),
              ),
            ),
            const SizedBox(height: 16),
          ],
        ),
      ),
    );
  }
}

// ============================================================
// 카메라 / 전처리 / 요청
// ============================================================

class AuthCameraScreen extends StatefulWidget {
  const AuthCameraScreen({super.key});

  @override
  State<AuthCameraScreen> createState() => _AuthCameraScreenState();
}

class _AuthCameraScreenState extends State<AuthCameraScreen>
    with WidgetsBindingObserver {
  final AuthFlow flow = AuthFlow();

  final FaceDetector detector = FaceDetector(
    options: FaceDetectorOptions(
      performanceMode: FaceDetectorMode.accurate,
      enableTracking: false,
      enableLandmarks: false,
      enableClassification: false,
      minFaceSize: 0.10,
    ),
  );

  CameraController? controller;
  Timer? captureTimer;
  Timer? uiTimer;
  Timer? blinkTimer;

  bool busy = false;
  bool foreground = true;
  bool disposing = false;
  bool navigated = false;
  bool lightOn = false;
  bool closingDetector = false;
  int lightRevision = -1;

  String connection = '카메라 준비 중';
  String? error;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    flow.addListener(onFlowChanged);

    initializeCamera();

    uiTimer = Timer.periodic(
      const Duration(milliseconds: 200),
          (_) {
        if (!mounted || !foreground || navigated) return;
        flow.tick();
      },
    );
  }

  Future<void> initializeCamera() async {
    if (camerasList.isEmpty) {
      if (mounted) {
        setState(() => error = '사용 가능한 카메라가 없습니다.');
      }
      return;
    }

    final camera = camerasList.firstWhere(
          (c) => c.lensDirection == CameraLensDirection.front,
      orElse: () => camerasList.first,
    );

    final newController = CameraController(
      camera,
      ResolutionPreset.high,
      enableAudio: false,
    );

    try {
      await newController.initialize();
      // await newController.lockCaptureOrientation(
      //   DeviceOrientation.portraitUp,
      // );

      if (!mounted || disposing) {
        await newController.dispose();
        return;
      }

      controller = newController;

      setState(() {
        connection = '서버 요청 대기: $serverBaseUrl';
      });

      captureTimer = Timer.periodic(
        const Duration(milliseconds: 500),
            (_) => captureAndPredict(),

      );
    } catch (e) {
      await newController.dispose();

      if (mounted) {
        setState(() => error = '카메라 초기화 실패: $e');
      }
    }
  }

  void onFlowChanged() {
    if (!mounted || disposing) return;

    // 단계 변경마다 조명 타이머 정리
    if (lightRevision != flow.revision) {
      lightRevision = flow.revision;
      blinkTimer?.cancel();

      lightOn = flow.stage == AuthStage.flash ||
          flow.stage == AuthStage.blinking;

      if (flow.stage == AuthStage.blinking) {
        blinkTimer = Timer.periodic(blinkInterval, (_) {
          if (!mounted || disposing) return;
          setState(() => lightOn = !lightOn);
        });
      }
    }

    setState(() {});

    if (!flow.finished || navigated) return;

    navigated = true;
    captureTimer?.cancel();
    uiTimer?.cancel();
    blinkTimer?.cancel();

    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;

      Navigator.pushReplacement(
        context,
        MaterialPageRoute<void>(
          builder: (_) => flow.stage == AuthStage.success
              ? const DemoBankScreen(method: '얼굴 라이브니스 시연')
              : LockScreen(reason: flow.lockReason),
        ),
      );
    });
  }

  Future<void> captureAndPredict() async {
    final camera = controller;

    if (disposing ||
        !mounted ||
        !foreground ||
        navigated ||
        flow.finished ||
        busy ||
        camera == null ||
        !camera.value.isInitialized ||
        !flow.readyToCapture) {
      return;
    }

    busy = true;

    String? originalPath;
    File? preparedFile;

    final requestRevision = flow.revision;
    final requestStage = flow.stage;
    final capturedAt = DateTime.now();

    try {
      final picture = await camera.takePicture();
      originalPath = picture.path;

      var decoded = img.decodeImage(await picture.readAsBytes());

      if (decoded == null) {
        throw Exception('카메라 이미지 디코딩 실패');
      }

      decoded = img.bakeOrientation(decoded);

      final side = min(decoded.width, decoded.height);
      const int cropOffsetX = 0; // 얼굴이 오른쪽에 치우쳐 있으므로 +값으로 조정 (필요시 80~200 사이로 미세 조정)
      final x = ((decoded.width - side) ~/ 2 + cropOffsetX)
          .clamp(0, decoded.width - side);
      final y = (decoded.height - side) ~/ 2;

      var cropped = img.copyCrop(
        decoded,
        x: x,
        y: y,
        width: side,
        height: side,
      );

      if (mirrorUpload) {
        cropped = img.flipHorizontal(cropped);
      }

      // 서버가 최종 224 리사이즈와 정규화를 담당.
      // ML Kit 자세 추정용으로도 같은 JPEG 사용.
      if (cropped.width > 640) {
        cropped = img.copyResize(
          cropped,
          width: 640,
          interpolation: img.Interpolation.linear,
        );
      }

      final bytes = img.encodeJpg(cropped, quality: 92);
      final temp = await getTemporaryDirectory();

      preparedFile = File(
        '${temp.path}/face_${DateTime.now().microsecondsSinceEpoch}.jpg',
      );

      await preparedFile.writeAsBytes(bytes, flush: true);

      final faces = await detector.processImage(
        InputImage.fromFilePath(preparedFile.path),
      );

      if (!mounted ||
          disposing ||
          !foreground ||
          requestRevision != flow.revision) {
        return;
      }

      // Real/Print/Replay内の顔も顔として検出し得る。
      // ML Kitの顔検出はライブネス判定ではない。
      if (faces.length != 1) {
        flow.invalidFace();
        return;
      }

      final prediction = await ApiService.predict(
        stage: requestStage,
        bytes: bytes,
      );

      if (!mounted ||
          disposing ||
          !foreground ||
          requestRevision != flow.revision ||
          requestStage != flow.stage) {
        return;
      }

      setState(() {
        connection = 'API応答正常: ${requestStage.apiName}'
            .replaceFirst('API応答正常', 'API 응답 정상');
      });

      flow.accept(
        prediction,
        capturedAt,
        yaw: faces.single.headEulerAngleY,
      );
    } catch (e) {
      debugPrint('撮影/推論エラー: $e');

      if (mounted &&
          !disposing &&
          foreground &&
          requestRevision == flow.revision) {
        setState(() {
          connection = '통신 또는 처리 오류: $e';
        });

        flow.networkError();
      }
    } finally {
      // 촬영/전처리 임시 파일만 정리
      if (originalPath != null) {
        try {
          final file = File(originalPath);
          if (await file.exists()) await file.delete();
        } catch (_) {}
      }

      if (preparedFile != null) {
        try {
          if (await preparedFile.exists()) {
            await preparedFile.delete();
          }
        } catch (_) {}
      }

      busy = false;

      if (disposing) {
        await closeDetector();
      }
    }
  }

  Future<void> closeDetector() async {
    if (closingDetector) return;
    closingDetector = true;
    await detector.close();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    foreground = state == AppLifecycleState.resumed;

    if (!foreground) {
      blinkTimer?.cancel();
      lightOn = false;

      if (!flow.finished) {
        flow.reset();
      }
    } else if (mounted && !flow.finished) {
      // 카메라 플러그인/기기에 따라 복귀 후 재시작 필요
      setState(() {
        connection = '복귀했습니다. 카메라가 멈췄다면 뒤로 간 뒤 다시 시작하세요';
      });
    }
  }

  @override
  void dispose() {
    disposing = true;
    captureTimer?.cancel();
    uiTimer?.cancel();
    blinkTimer?.cancel();

    WidgetsBinding.instance.removeObserver(this);
    flow.removeListener(onFlowChanged);
    flow.dispose();

    controller?.dispose();

    if (!busy) {
      unawaited(closeDetector());
    }

    super.dispose();
  }

  Widget buildCamera() {
    final camera = controller;

    if (camera == null || !camera.value.isInitialized) {
      return const SizedBox(
        height: 280,
        child: Center(
          child: CircularProgressIndicator(),
        ),
      );
    }

    final previewSize = camera.value.previewSize;

    if (previewSize == null) {
      return const SizedBox(
        height: 280,
        child: Center(
          child: CircularProgressIndicator(),
        ),
      );
    }

    return ClipRRect(
      borderRadius: BorderRadius.circular(22),
      child: AspectRatio(
        aspectRatio: 1,
        child: Stack(
          fit: StackFit.expand,
          children: [
            // 기존 중앙 정사각형 미리보기 유지
            ClipRect(
              child: FittedBox(
                fit: BoxFit.cover,
                child: SizedBox(
                  width: previewSize.height,
                  height: previewSize.width,
                  child: CameraPreview(camera),
                ),
              ),
            ),

            // Python 수집 코드와 같은 고정 타원·선·점 가이드
            const Positioned.fill(
              child: IgnorePointer(
                child: CustomPaint(
                  painter: FaceWireframePainter(),
                ),
              ),
            ),

            // 기존 회전 단계 안내 유지
            if (flow.stage == AuthStage.rotate)
              Align(
                alignment: Alignment.topCenter,
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 6,
                    ),
                    decoration: BoxDecoration(
                      color: Colors.black.withOpacity(0.65),
                      borderRadius: BorderRadius.circular(10),
                    ),
                    child: Text(
                      '${flow.turnRound}차 · ${flow.requestedDirection}',
                      style: const TextStyle(
                        color: Colors.orangeAccent,
                        fontSize: 24,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ),
                ),
              ),

            const Align(
              alignment: Alignment.bottomCenter,
              child: Padding(
                padding: EdgeInsets.all(10),
                child: Text(
                  '초록색 타원에 얼굴을 맞춰 주세요',
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    color: Colors.white,
                    backgroundColor: Colors.black54,
                    fontSize: 12,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget buildScores() {
    final latest = flow.latest;

    if (latest == null) {
      return const Text(
        '모델 점수 대기 중',
        style: TextStyle(color: Colors.white70),
      );
    }

    return Column(
      children: [
        Text(
          '${latest.label} · ${(latest.confidence * 100).toStringAsFixed(1)}점',
          style: const TextStyle(
            color: Colors.white,
            fontWeight: FontWeight.bold,
            fontSize: 19,
          ),
        ),
        const SizedBox(height: 12),
        for (final entry in latest.scores.entries)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Row(
              children: [
                SizedBox(
                  width: 120,
                  child: Text(
                    entry.key,
                    style: const TextStyle(
                      color: Colors.white70,
                      fontSize: 11,
                    ),
                  ),
                ),
                Expanded(
                  child: LinearProgressIndicator(
                    value: entry.value.clamp(0.0, 1.0).toDouble(),
                    backgroundColor: Colors.white12,
                  ),
                ),
                const SizedBox(width: 8),
                Text(
                  '${(entry.value * 100).toStringAsFixed(1)}',
                  style: const TextStyle(color: Colors.white70),
                ),
              ],
            ),
          ),
        const Text(
          'Softmax 점수이며 실제 정답 확률을 보장하지 않습니다.',
          style: TextStyle(color: Colors.white54, fontSize: 10),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    // 이미지에 흰색을 합성하지 않고,
    // 카메라 주변 화면을 밝게 표시하여 실제 반사 조명을 만듦.
    final background = flow.illuminated
        ? (lightOn ? Colors.white : Colors.black)
        : const Color(0xFF10131B);

    return Scaffold(
      backgroundColor: background,
      appBar: AppBar(
        title: const Text('얼굴 위변조 검사'),
        backgroundColor: background,
        foregroundColor: lightOn ? Colors.black : Colors.white,
        actions: [
          IconButton(
            onPressed: flow.reset,
            icon: const Icon(Icons.refresh),
            tooltip: '처음부터',
          ),
        ],
      ),
      body: SafeArea(
        child: error != null
            ? Center(child: Text(error!))
            : SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: Column(
            children: [
              // 주변 조명 면적을 확보
              const SizedBox(height: 20),
              Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: Colors.black87,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Column(
                  children: [
                    Text(
                      flow.stage.title,
                      style: const TextStyle(
                        color: Colors.white,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 5),
                    Text(
                      connection,
                      textAlign: TextAlign.center,
                      style: const TextStyle(
                        color: Colors.white60,
                        fontSize: 10,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 20),
              buildCamera(),
              const SizedBox(height: 20),
              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: const Color(0xFF202633),
                  borderRadius: BorderRadius.circular(18),
                ),
                child: Column(
                  children: [
                    Text(
                      flow.message,
                      textAlign: TextAlign.center,
                      style: const TextStyle(
                        color: Colors.white,
                        height: 1.5,
                      ),
                    ),
                    const SizedBox(height: 12),
                    LinearProgressIndicator(value: flow.progress),
                    const SizedBox(height: 16),
                    buildScores(),
                  ],
                ),
              ),
              const SizedBox(height: 60),
            ],
          ),
        ),
      ),
    );
  }
}

// ============================================================
// 잠금 / 시연 비밀번호
// ============================================================

class LockScreen extends StatelessWidget {
  const LockScreen({super.key, required this.reason});

  final String reason;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('추가 인증 필요'),
        automaticallyImplyLeading: false,
      ),
      body: Padding(
        padding: const EdgeInsets.all(28),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const Icon(Icons.lock, color: Colors.redAccent, size: 80),
            const SizedBox(height: 24),
            Text(reason, textAlign: TextAlign.center),
            const SizedBox(height: 24),
            FilledButton(
              onPressed: () {
                Navigator.pushReplacement(
                  context,
                  MaterialPageRoute<void>(
                    builder: (_) => const PasswordScreen(),
                  ),
                );
              },
              child: const Text('시연 비밀번호 사용'),
            ),
            TextButton(
              onPressed: () {
                Navigator.popUntil(context, (route) => route.isFirst);
              },
              child: const Text('처음부터 다시 시작'),
            ),
          ],
        ),
      ),
    );
  }
}

class PasswordScreen extends StatefulWidget {
  const PasswordScreen({super.key});

  @override
  State<PasswordScreen> createState() => _PasswordScreenState();
}

class _PasswordScreenState extends State<PasswordScreen> {
  final controller = TextEditingController();
  String? error;

  void submit() {
    if (controller.text != demoPassword) {
      setState(() => error = '비밀번호가 일치하지 않습니다.');
      return;
    }

    Navigator.pushReplacement(
      context,
      MaterialPageRoute<void>(
        builder: (_) => const DemoBankScreen(method: '시연 비밀번호'),
      ),
    );
  }

  @override
  void dispose() {
    controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('시연용 비밀번호')),
      body: Padding(
        padding: const EdgeInsets.all(28),
        child: Column(
          children: [
            const Text(
              '개발·발표용 고정 비밀번호입니다.\n'
                  '실제 사용자 인증으로 사용하지 마세요.',
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 24),
            TextField(
              controller: controller,
              obscureText: true,
              keyboardType: TextInputType.number,
              maxLength: 6,
              inputFormatters: [
                FilteringTextInputFormatter.digitsOnly,
              ],
              onSubmitted: (_) => submit(),
              decoration: InputDecoration(
                labelText: '비밀번호',
                errorText: error,
                border: const OutlineInputBorder(),
              ),
            ),
            const Text('시연 비밀번호: 123456'),
            const SizedBox(height: 20),
            FilledButton(
              onPressed: submit,
              child: const Text('시연 화면으로 이동'),
            ),
          ],
        ),
      ),
    );
  }
}

// ============================================================
// 데모 화면
// ============================================================

class DemoBankScreen extends StatelessWidget {
  const DemoBankScreen({super.key, required this.method});

  final String method;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('DEMO BANK'),
        automaticallyImplyLeading: false,
        actions: [
          IconButton(
            onPressed: () {
              Navigator.popUntil(context, (route) => route.isFirst);
            },
            icon: const Icon(Icons.logout),
          ),
        ],
      ),
      body: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const SizedBox(height: 30),
            const Icon(Icons.check_circle, color: Colors.green, size: 64),
            const SizedBox(height: 16),
            const Text(
              '시연 화면 진입 완료',
              style: TextStyle(fontSize: 25, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 12),
            Text('진입 방식: $method'),
            const SizedBox(height: 24),
            const Card(
              child: Padding(
                padding: EdgeInsets.all(24),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('민재범님의 시연 계좌'),
                    SizedBox(height: 14),
                    Text(
                      '1,234,567원',
                      style: TextStyle(
                        fontSize: 30,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    SizedBox(height: 10),
                    Text('실제 계좌·거래 기능이 없는 데모 화면입니다.'),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 24),
            const Text(
              '이 결과는 등록 사용자와의 동일인 확인이 아닙니다.\n'
                  '금융 서비스의 실제 인증 완료를 의미하지 않습니다.',
              style: TextStyle(color: Colors.black54, height: 1.5),
            ),
          ],
        ),
      ),
    );
  }
}


// ============================================================
// Python 수집 코드의 고정 얼굴 가이드
//
// 기준 영역: 500 × 500
// 중심: (250, 250)
// 초록 타원 반지름: 가로 110 / 세로 145
//
// 실제 얼굴 검출 랜드마크가 아닌 고정된 촬영 안내입니다.
// ============================================================

class FaceWireframePainter extends CustomPainter {
  const FaceWireframePainter();

  @override
  void paint(Canvas canvas, Size size) {
    if (size.width <= 0 || size.height <= 0) return;

    const referenceSize = 500.0;

    final scale = size.shortestSide / referenceSize;

    final offsetX = (size.width - referenceSize * scale) / 2;
    final offsetY = (size.height - referenceSize * scale) / 2;

    canvas.save();
    canvas.translate(offsetX, offsetY);
    canvas.scale(scale);

    // --------------------------------------------------------
    // 노란색 크롭 영역
    // --------------------------------------------------------

    final boxPaint = Paint()
      ..color = const Color(0xFFFFFF00)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2
      ..isAntiAlias = true;

    canvas.drawRect(
      const Rect.fromLTWH(1, 1, 498, 498),
      boxPaint,
    );

    // 이후 좌표는 얼굴 중심을 기준으로 지정
    canvas.translate(250, 250);

    // --------------------------------------------------------
    // 초록색 얼굴 타원
    // Python: face_w = 110, face_h = 145
    // --------------------------------------------------------

    final ovalPaint = Paint()
      ..color = const Color(0xFF00FF00)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1
      ..isAntiAlias = true;

    canvas.drawOval(
      const Rect.fromLTWH(
        -110,
        -145,
        220,
        290,
      ),
      ovalPaint,
    );

    // --------------------------------------------------------
    // Python 원본과 동일한 상대 좌표
    // --------------------------------------------------------

    const points = <Offset>[
      Offset(-55, -50), // 0: foreheadLeft
      Offset(55, -50),  // 1: foreheadRight
      Offset(0, -40),   // 2: browMid

      Offset(-65, -20), // 3: eyeLL
      Offset(-20, -15), // 4: eyeLR
      Offset(-42, -30), // 5: eyeLTop
      Offset(-42, -20), // 6: eyeLPupil

      Offset(20, -15),  // 7: eyeRL
      Offset(65, -20),  // 8: eyeRR
      Offset(42, -30),  // 9: eyeRTop
      Offset(42, -20),  // 10: eyeRPupil

      Offset(0, 0),    // 11: noseBridge
      Offset(0, 30),   // 12: noseTip
      Offset(-15, 25), // 13: noseL
      Offset(15, 25),  // 14: noseR

      Offset(-45, 80), // 15: lipL
      Offset(45, 80),  // 16: lipR
      Offset(0, 70),   // 17: lipTop
      Offset(0, 95),   // 18: lipBottom
    ];

    // --------------------------------------------------------
    // Python cv2.line()과 동일한 연결
    // --------------------------------------------------------

    const edges = <List<int>>[
      // 이마
      [0, 2],
      [2, 1],
      [0, 5],
      [1, 9],

      // 왼쪽 눈
      [0, 3],
      [3, 5],
      [5, 4],
      [3, 4],
      [4, 11],
      [5, 11],

      // 오른쪽 눈
      [1, 8],
      [8, 9],
      [9, 7],
      [7, 8],
      [7, 11],
      [9, 11],

      // 코와 뺨
      [11, 13],
      [11, 14],
      [13, 12],
      [14, 12],
      [4, 13],
      [7, 14],

      // 입
      [12, 17],
      [13, 15],
      [14, 16],
      [15, 17],
      [16, 17],
      [15, 18],
      [16, 18],
      [17, 18],
    ];

    final linePaint = Paint()
      ..color = Colors.white
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1
      ..strokeCap = StrokeCap.round
      ..isAntiAlias = true;

    for (final edge in edges) {
      canvas.drawLine(
        points[edge[0]],
        points[edge[1]],
        linePaint,
      );
    }

    // --------------------------------------------------------
    // 주요 포인트: Python과 동일하게 반지름 3
    // --------------------------------------------------------

    final pointPaint = Paint()
      ..color = Colors.white
      ..style = PaintingStyle.fill
      ..isAntiAlias = true;

    for (final point in points) {
      canvas.drawCircle(
        point,
        3,
        pointPaint,
      );
    }

    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant FaceWireframePainter oldDelegate) {
    return false;
  }
}