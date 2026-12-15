// 기말 프로젝트(홈트 동작 분류: squat / lunge / jumping_jack) 데모 화면
//  - 왼쪽: 원본 영상 (2D 관절, 가려진 관절은 속이 빈 원)
//  - 오른쪽: 3D 관절. 모델 입력처럼 몸을 정면으로 돌린 MediaPipe 3D 좌표
//      밝은 관절 = 카메라에 보인 관절, 어두운 관절 = 가려진 관절(visibility 낮음)
//      회색 팔 = 모델 입력에서 뺀 관절, 몸 색 = 모델의 예측, 폰 모양 = 영상을 찍은 폰이 몸의 어느 쪽에 있었는지
//      (가이드: 데모에 모델 설명은 넣지 않음 → 화면 글자는 표시 방법만 적고, 입력 처리 설명은 보고서에 적음)
//  - 위: 예측, 정답, 판정(CORRECT / WRONG / NO ANSWER), 클래스별 확률 (최근 0.5초 평균)
//  - 아래: 클립 전체의 정답 줄과 예측 줄, 틀린 곳, 지금 위치. 틀린 프레임은 화면 전체에 빨간 테두리
// 데이터: 파이썬 scripts/p10_unity_export.py가 만든 results/unity 폴더 (과제 3처럼 CSV로 주고받음)
//  예측·판정·확률은 파이썬 데모(p9_demo.py)와 같은 값이다 (p10이 내보낼 때 한 줄씩 대조함)
// 녹화: 메뉴 HomeWorkout → 2. 데모 MP4 녹화 (편집기에서만)
//  프레임을 하나씩 그려서 바로 MP4에 넣기 때문에, 컴퓨터가 느려도 30fps 시간이 정확하다.
// 조작: Space 재생/정지 · ←/→ 한 프레임 · ↑/↓ 속도 · N/P 다음/앞 클립 · R 처음 · O 자동 회전 · 우클릭 드래그 회전 · 휠 확대
using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
using UnityEngine.InputSystem;
#endif
#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.Media;
#endif

public class HomeWorkoutViewer : MonoBehaviour
{
    public const string RecordFlagKey = "HomeWorkout_RecordOnPlay";
    public const int OutW = 1920;
    public const int OutH = 1080;
    public const int Fps = 30;
    const float VideoW = 608f;        // 왼쪽 영상 칸 폭 (높이 1080의 9:16)
    const float TitleSeconds = 3.5f;  // OpenCV 데모와 같은 제목 화면 길이
    const int NJ = 33;
    const float StripX = 760f;
    const float StripW = 1130f;
    const float BoneW = 0.045f;
    const float ArmBoneW = 0.028f;

    [Header("데이터: p10_unity_export.py가 만든 results/unity 폴더 (메뉴 '1. 장면 만들기'가 채움)")]
    public string dataDir = "";

    [Header("재생")]
    [Range(0.125f, 4f)] public float speed = 1f;
    public bool playOnStart = true;
    public bool showTitle = true;

    [Header("3D 보기")]
    public bool autoOrbit = true;
    public float baseYaw = -35f;
    public float orbitAmplitude = 20f;
    public float orbitPeriod = 14f;
    public float camPitch = 12f;
    public float camDistance = 4.2f;
    public float pivotHeight = 1.0f;
    public float camFov = 40f;
    public float phoneDistance = 1.3f;
    public float phoneHeight = 1.15f;

    [Header("녹화 (편집기에서만)")]
    [Tooltip("비워 두면 데이터 폴더의 한 단계 위(results)에 demo_unity.mp4")]
    public string outputFile = "";
    [Tooltip("녹화본이 위아래로 뒤집혀 나오면 켜고 다시 녹화")]
    public bool flipVertical = false;

    // ------------------------------------------------------------------ 데이터
    class ClipData
    {
        public int number;
        public string caption = "";
        public string file = "";
        public int frames;
        public bool hasFrames;
        public int start;  // 클립들을 이어 붙였을 때 이 클립의 첫 프레임 (제목 화면 제외)
        public Vector3[][] pos;
        public float[][] vis;
        public float[] timeS;
        public float[] camYaw;
        public string[] answer, answerText, state, pred, predText, status;
        public float[][] probs;  // 답이 없는 프레임은 null
        public Texture2D stripAnswer, stripPred, stripWrong;
    }

    readonly List<ClipData> clips = new List<ClipData>();
    readonly List<string> classKeys = new List<string>();
    string loadError = "";
    bool ready;

    // ------------------------------------------------------------------ 재생 상태
    int titleFrames;
    int totalFrames;
    int globalFrame = -1;
    bool inTitle = true;
    int curClip;
    int curFrame;
    bool playing;
    float clock;
    bool recording;
    int loadedClip = -1;
    int loadedFrame = -1;
    bool frameOk;
    Texture2D frameTex;

    // ------------------------------------------------------------------ 3D
    Camera cam;
    Camera bgCam;
    Shader litShader;
    Material lineMat;
    readonly Transform[] jointT = new Transform[NJ];
    readonly Material[] jointMat = new Material[NJ];
    Transform headT;
    Material headMat;
    Transform[] bodyBoneT;
    Material[] bodyBoneMat;
    Transform[] armBoneT;
    Material[] armBoneMat;
    Transform neckT;
    Material neckMat;
    Transform phoneT;
    LineRenderer sightLine;
    float userYaw;
    float userPitch;
    float zoom = 1f;

    static readonly int[] BodyJoints = { 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 };
    static readonly int[] ArmJoints = { 13, 14, 15, 16 };
    static readonly int[,] BodyBonePairs =
    {
        { 11, 12 }, { 11, 23 }, { 12, 24 }, { 23, 24 },
        { 23, 25 }, { 25, 27 }, { 27, 29 }, { 29, 31 }, { 27, 31 },
        { 24, 26 }, { 26, 28 }, { 28, 30 }, { 30, 32 }, { 28, 32 },
    };
    static readonly int[,] ArmBonePairs = { { 11, 13 }, { 13, 15 }, { 12, 14 }, { 14, 16 } };

    // ------------------------------------------------------------------ 색 (클래스·판정 색은 OpenCV 데모와 같음)
    static readonly Color BgPanel = new Color32(16, 17, 20, 255);
    static readonly Color Bg3D = new Color32(27, 29, 34, 255);
    static readonly Color HudBox = new Color(0.045f, 0.045f, 0.055f, 0.82f);
    static readonly Color SeenJoint = new Color32(252, 242, 214, 255);
    static readonly Color HiddenJoint = new Color32(64, 64, 72, 255);
    static readonly Color ArmGray = new Color32(118, 118, 124, 255);
    static readonly Color PhoneColor = new Color32(214, 218, 228, 255);
    static readonly Color TextMain = new Color32(242, 242, 242, 255);
    static readonly Color TextDim = new Color32(176, 179, 186, 255);
    static readonly Color LightRed = new Color32(255, 112, 112, 255);
    static readonly Color WrongRed = new Color32(220, 40, 40, 255);

    static Color KeyColor(string key)
    {
        switch (key)
        {
            case "jumping_jack": return new Color32(255, 165, 0, 255);
            case "lunge": return new Color32(60, 180, 75, 255);
            case "squat": return new Color32(40, 120, 220, 255);
            case "none":
            case "still": return new Color32(150, 150, 150, 255);
            default: return new Color32(90, 90, 90, 255);  // gap, wait
        }
    }

    static Color StatusColor(string s)
    {
        if (s == "CORRECT") return new Color32(40, 170, 70, 255);
        if (s == "WRONG") return WrongRed;
        return new Color32(120, 120, 120, 255);
    }

    static string ClassName(string key) { return key.Replace('_', ' ').ToUpperInvariant(); }

    // ------------------------------------------------------------------ 녹화
#if UNITY_EDITOR
    MediaEncoder encoder;
#endif
    Texture2D outTex;
    Texture2D screenTex;

    // ------------------------------------------------------------------ 글자
    Font uiFont;
    GUIStyle sCaption, sLabel, sBig, sAnswer, sBadge, sPct, sTitle, sTitleClass, sTitleLine, sCenter, sHelp, sTag;

    // ================================================================== 시작
    void Start()
    {
        bool recordRequested = false;
#if UNITY_EDITOR
        recordRequested = SessionState.GetBool(RecordFlagKey, false);
        SessionState.SetBool(RecordFlagKey, false);
#endif
        Application.runInBackground = true;
        QualitySettings.antiAliasing = 8;
        bool srp = UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline != null;
        litShader = srp ? Shader.Find("Universal Render Pipeline/Lit") : Shader.Find("Standard");
        if (litShader == null) litShader = Shader.Find("Standard");
        lineMat = new Material(Shader.Find("Sprites/Default"));

        ready = LoadAll();
        SetupScene();
        if (!ready)
        {
            Debug.LogError("[HomeWorkout] " + loadError);
            return;
        }

        titleFrames = showTitle ? Mathf.RoundToInt(TitleSeconds * Fps) : 0;
        int g = 0;
        foreach (ClipData c in clips)
        {
            c.start = g;
            g += c.frames;
        }
        totalFrames = titleFrames + g;
        frameTex = new Texture2D(2, 2, TextureFormat.RGB24, false);
        frameTex.wrapMode = TextureWrapMode.Clamp;
        frameTex.filterMode = FilterMode.Bilinear;

        SetGlobalFrame(0);
        UpdateCamera();
        Debug.Log($"[HomeWorkout] 클립 {clips.Count}개, {totalFrames}프레임 ({totalFrames / (float)Fps:0.0}초) 불러옴: {dataDir}");

        if (recordRequested)
        {
#if UNITY_EDITOR
            StartCoroutine(RecordRoutine());
#endif
            return;
        }
        playing = playOnStart;
    }

    void OnDisable()
    {
#if UNITY_EDITOR
        if (encoder != null)
        {
            encoder.Dispose();
            encoder = null;
            Debug.LogWarning("[HomeWorkout] 녹화가 중간에 멈췄어. 파일이 끝까지 안 들어갔을 수 있으니 다시 녹화해 줘.");
        }
#endif
    }

    // ================================================================== CSV 읽기
    static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    static float F(string s)
    {
        if (string.IsNullOrEmpty(s)) return float.NaN;
        return float.Parse(s, NumberStyles.Float, Inv);
    }

    static int I(string s) { return int.Parse(s.Trim(), NumberStyles.Integer, Inv); }

    static string[] ReadLines(string path)
    {
        string text = File.ReadAllText(path, Encoding.UTF8);
        if (text.Length > 0 && text[0] == '﻿') text = text.Substring(1);
        return text.Replace("\r", "").Split('\n');
    }

    // 따옴표 안의 쉼표를 지키는 CSV 한 줄 나누기 (클립 설명에 쉼표가 있음)
    static List<string> SplitCsv(string line)
    {
        List<string> res = new List<string>();
        StringBuilder sb = new StringBuilder();
        bool quoted = false;
        for (int i = 0; i < line.Length; i++)
        {
            char ch = line[i];
            if (quoted)
            {
                if (ch == '"')
                {
                    if (i + 1 < line.Length && line[i + 1] == '"') { sb.Append('"'); i++; }
                    else quoted = false;
                }
                else sb.Append(ch);
            }
            else if (ch == '"') quoted = true;
            else if (ch == ',') { res.Add(sb.ToString()); sb.Length = 0; }
            else sb.Append(ch);
        }
        res.Add(sb.ToString());
        return res;
    }

    bool LoadAll()
    {
        clips.Clear();
        classKeys.Clear();
        if (string.IsNullOrEmpty(dataDir) || !File.Exists(Path.Combine(dataDir, "clips.csv")))
        {
            loadError = "results/unity 폴더를 못 찾았어 (" + dataDir + "). 파이썬에서 scripts/p10_unity_export.py를 돌린 뒤, " +
                        "메뉴 HomeWorkout → 1. 장면 만들기를 다시 눌러 줘.";
            return false;
        }
        try
        {
            string[] lines = ReadLines(Path.Combine(dataDir, "clips.csv"));
            for (int i = 1; i < lines.Length; i++)
            {
                if (lines[i].Trim().Length == 0) continue;
                List<string> f = SplitCsv(lines[i]);
                ClipData c = new ClipData();
                c.number = I(f[0]);
                c.caption = f[1];
                c.file = f[2];
                c.frames = I(f[3]);
                c.hasFrames = f.Count > 5 && f[5].Trim() == "1";
                if (c.frames <= 0) continue;
                LoadPose(c);
                LoadPred(c);
                BuildStrips(c);
                clips.Add(c);
            }
        }
        catch (Exception e)
        {
            loadError = "CSV를 읽다가 문제가 생겼어: " + e.Message;
            return false;
        }
        if (clips.Count == 0)
        {
            loadError = "clips.csv에 클립이 없어.";
            return false;
        }
        return true;
    }

    void LoadPose(ClipData c)
    {
        string[] lines = ReadLines(Path.Combine(dataDir, "clip" + c.number + "_pose.csv"));
        c.pos = new Vector3[c.frames][];
        c.vis = new float[c.frames][];
        for (int k = 0; k < c.frames; k++)
        {
            c.pos[k] = new Vector3[NJ];
            c.vis[k] = new float[NJ];
        }
        for (int i = 1; i < lines.Length; i++)
        {
            string line = lines[i];
            if (line.Length == 0) continue;
            string[] s = line.Split(',');
            if (s.Length < 6) continue;
            int k = I(s[0]);
            int j = I(s[1]);
            if (k < 0 || k >= c.frames || j < 0 || j >= NJ) continue;
            c.pos[k][j] = new Vector3(F(s[2]), F(s[3]), F(s[4]));
            c.vis[k][j] = F(s[5]);
        }
    }

    void LoadPred(ClipData c)
    {
        string[] lines = ReadLines(Path.Combine(dataDir, "clip" + c.number + "_pred.csv"));
        List<string> head = SplitCsv(lines[0]);
        int iT = head.IndexOf("time_s"), iA = head.IndexOf("answer"), iAT = head.IndexOf("answer_text");
        int iS = head.IndexOf("state"), iP = head.IndexOf("pred"), iPT = head.IndexOf("pred_text");
        int iSt = head.IndexOf("status"), iY = head.IndexOf("cam_yaw_deg");
        List<int> pCols = new List<int>();
        List<string> keys = new List<string>();
        for (int h = 0; h < head.Count; h++)
        {
            if (head[h].StartsWith("p_"))
            {
                pCols.Add(h);
                keys.Add(head[h].Substring(2));
            }
        }
        if (classKeys.Count == 0) classKeys.AddRange(keys);

        int n = c.frames;
        c.timeS = new float[n];
        c.camYaw = new float[n];
        c.answer = new string[n];
        c.answerText = new string[n];
        c.state = new string[n];
        c.pred = new string[n];
        c.predText = new string[n];
        c.status = new string[n];
        c.probs = new float[n][];
        for (int i = 1; i < lines.Length; i++)
        {
            if (lines[i].Length == 0) continue;
            List<string> f = SplitCsv(lines[i]);
            int k = I(f[0]);
            if (k < 0 || k >= n) continue;
            c.timeS[k] = F(f[iT]);
            c.answer[k] = f[iA];
            c.answerText[k] = f[iAT];
            c.state[k] = f[iS];
            c.pred[k] = f[iP];
            c.predText[k] = f[iPT];
            c.status[k] = f[iSt];
            c.camYaw[k] = iY >= 0 ? F(f[iY]) : 0f;
            if (c.state[k] == "ok")
            {
                float[] p = new float[pCols.Count];
                for (int q = 0; q < pCols.Count; q++) p[q] = F(f[pCols[q]]);
                c.probs[k] = p;
            }
        }
    }

    // 클립 전체를 아래 줄 폭에 맞게 줄인 그림 (OpenCV 데모와 같은 방식: 한 칸 = 프레임 x * n / 폭)
    void BuildStrips(ClipData c)
    {
        int w = (int)StripW;
        c.stripAnswer = NewStrip(w);
        c.stripPred = NewStrip(w);
        c.stripWrong = NewStrip(w);
        Color32[] a = new Color32[w], p = new Color32[w], r = new Color32[w];
        for (int x = 0; x < w; x++)
        {
            int k = Mathf.Min(c.frames - 1, (int)((long)x * c.frames / w));
            a[x] = KeyColor(c.answer[k] ?? "wait");
            p[x] = KeyColor(c.pred[k] ?? "wait");
            r[x] = c.status[k] == "WRONG" ? (Color32)WrongRed : new Color32(0, 0, 0, 0);
        }
        c.stripAnswer.SetPixels32(a);
        c.stripPred.SetPixels32(p);
        c.stripWrong.SetPixels32(r);
        c.stripAnswer.Apply(false);
        c.stripPred.Apply(false);
        c.stripWrong.Apply(false);
    }

    static Texture2D NewStrip(int w)
    {
        Texture2D t = new Texture2D(w, 1, TextureFormat.RGBA32, false);
        t.filterMode = FilterMode.Point;
        t.wrapMode = TextureWrapMode.Clamp;
        return t;
    }

    // ================================================================== 장면 만들기
    void SetupScene()
    {
        cam = Camera.main;
        if (cam == null)
        {
            GameObject cg = new GameObject("Main Camera");
            cg.tag = "MainCamera";
            cam = cg.AddComponent<Camera>();
        }
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = Bg3D;
        cam.rect = new Rect(VideoW / OutW, 0f, 1f - VideoW / OutW, 1f);
        cam.fieldOfView = camFov;
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 60f;
        cam.depth = 0f;
        cam.allowMSAA = true;

        // 왼쪽 영상 칸의 바탕을 칠하는 카메라 (아무것도 그리지 않고 화면 전체만 지움)
        GameObject bg = new GameObject("HW_BackgroundCamera");
        bgCam = bg.AddComponent<Camera>();
        bgCam.clearFlags = CameraClearFlags.SolidColor;
        bgCam.backgroundColor = BgPanel;
        bgCam.cullingMask = 0;
        bgCam.depth = cam.depth - 1f;
        bgCam.rect = new Rect(0f, 0f, 1f, 1f);

        Light sun = null;
        foreach (Light l in FindObjectsByType<Light>(FindObjectsSortMode.None))
        {
            if (l.type == LightType.Directional) { sun = l; break; }
        }
        if (sun == null)
        {
            sun = new GameObject("Directional Light").AddComponent<Light>();
            sun.type = LightType.Directional;
        }
        sun.transform.rotation = Quaternion.Euler(40f, -30f, 0f);
        sun.intensity = 1.1f;
        sun.shadows = LightShadows.Soft;
        sun.shadowStrength = 0.55f;
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.40f, 0.40f, 0.44f);

        GameObject floor = GameObject.CreatePrimitive(PrimitiveType.Quad);
        Destroy(floor.GetComponent<Collider>());
        floor.name = "HW_Floor";
        floor.transform.SetParent(transform, false);
        floor.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
        floor.transform.localScale = new Vector3(7f, 7f, 1f);
        Material fm = new Material(litShader);
        fm.mainTexture = MakeGridTexture();
        fm.mainTextureScale = new Vector2(14f, 14f);
        SetGloss(fm, 0.05f);
        floor.GetComponent<Renderer>().material = fm;

        Transform root = new GameObject("HW_Skeleton").transform;
        root.SetParent(transform, false);
        foreach (int j in BodyJoints) MakeJoint(root, j, 0.078f);
        foreach (int j in ArmJoints) MakeJoint(root, j, 0.05f);
        headT = MakeSphere(root, "head", 0.20f, out headMat);

        int nb = BodyBonePairs.GetLength(0);
        bodyBoneT = new Transform[nb];
        bodyBoneMat = new Material[nb];
        for (int b = 0; b < nb; b++)
            bodyBoneT[b] = MakeBone(root, $"bone_{BodyBonePairs[b, 0]}_{BodyBonePairs[b, 1]}", out bodyBoneMat[b]);
        int na = ArmBonePairs.GetLength(0);
        armBoneT = new Transform[na];
        armBoneMat = new Material[na];
        for (int b = 0; b < na; b++)
            armBoneT[b] = MakeBone(root, $"arm_{ArmBonePairs[b, 0]}_{ArmBonePairs[b, 1]}", out armBoneMat[b]);
        neckT = MakeBone(root, "neck", out neckMat);

        GameObject phone = GameObject.CreatePrimitive(PrimitiveType.Cube);
        Destroy(phone.GetComponent<Collider>());
        phone.name = "HW_Phone";
        phone.transform.SetParent(transform, false);
        phone.transform.localScale = new Vector3(0.16f, 0.30f, 0.025f);
        Material pm = new Material(litShader);
        SetColor(pm, PhoneColor);
        SetGloss(pm, 0.6f);
        phone.GetComponent<Renderer>().material = pm;
        phoneT = phone.transform;

        GameObject sl = new GameObject("HW_PhoneSight");
        sl.transform.SetParent(transform, false);
        sightLine = sl.AddComponent<LineRenderer>();
        sightLine.useWorldSpace = true;
        sightLine.positionCount = 2;
        sightLine.widthMultiplier = 0.012f;
        sightLine.material = lineMat;
        sightLine.startColor = new Color(1f, 1f, 1f, 0.45f);
        sightLine.endColor = new Color(1f, 1f, 1f, 0.08f);
        sightLine.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        sightLine.receiveShadows = false;

        if (!ready)
        {
            root.gameObject.SetActive(false);
            phone.SetActive(false);
            sl.SetActive(false);
        }
    }

    void MakeJoint(Transform parent, int j, float size)
    {
        Material m;
        jointT[j] = MakeSphere(parent, "joint_" + j, size, out m);
        jointMat[j] = m;
    }

    Transform MakeSphere(Transform parent, string name, float size, out Material m)
    {
        GameObject go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        Destroy(go.GetComponent<Collider>());
        go.name = name;
        go.transform.SetParent(parent, false);
        go.transform.localScale = Vector3.one * size;
        m = new Material(litShader);
        SetGloss(m, 0.45f);
        go.GetComponent<Renderer>().material = m;
        return go.transform;
    }

    Transform MakeBone(Transform parent, string name, out Material m)
    {
        GameObject go = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        Destroy(go.GetComponent<Collider>());
        go.name = name;
        go.transform.SetParent(parent, false);
        m = new Material(litShader);
        SetGloss(m, 0.35f);
        go.GetComponent<Renderer>().material = m;
        return go.transform;
    }

    static void SetColor(Material m, Color c)
    {
        if (m.HasProperty("_Color")) m.SetColor("_Color", c);
        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", c);
    }

    static void SetGloss(Material m, float v)
    {
        if (m.HasProperty("_Glossiness")) m.SetFloat("_Glossiness", v);
        if (m.HasProperty("_Smoothness")) m.SetFloat("_Smoothness", v);
    }

    static Texture2D MakeGridTexture()
    {
        const int N = 128;
        Texture2D tex = new Texture2D(N, N, TextureFormat.RGBA32, true);
        Color fill = new Color(0.20f, 0.21f, 0.24f, 1f);
        Color line = new Color(0.38f, 0.40f, 0.45f, 1f);
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++)
                tex.SetPixel(x, y, (x < 3 || y < 3) ? line : fill);
        tex.Apply(true);
        tex.wrapMode = TextureWrapMode.Repeat;
        tex.anisoLevel = 8;
        return tex;
    }

    // ================================================================== 한 프레임 보여 주기
    static float VisF(float v)
    {
        if (float.IsNaN(v)) return 0f;
        return Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.3f, 0.7f, v));
    }

    static Color Dim(Color c)
    {
        return new Color(c.r * 0.30f + 0.06f, c.g * 0.30f + 0.06f, c.b * 0.30f + 0.07f, 1f);
    }

    static void PlaceBone(Transform t, Vector3 a, Vector3 b, float width)
    {
        Vector3 d = b - a;
        float len = d.magnitude;
        if (len < 1e-5f || float.IsNaN(len))
        {
            t.gameObject.SetActive(false);
            return;
        }
        if (!t.gameObject.activeSelf) t.gameObject.SetActive(true);
        t.position = (a + b) * 0.5f;
        t.rotation = Quaternion.FromToRotation(Vector3.up, d / len);
        t.localScale = new Vector3(width, len * 0.5f, width);  // 기본 원기둥은 높이 2
    }

    void SetGlobalFrame(int g)
    {
        if (!ready) return;
        g = Mathf.Clamp(g, 0, totalFrames - 1);
        globalFrame = g;
        if (g < titleFrames)
        {
            inTitle = true;
            return;
        }
        inTitle = false;
        int r = g - titleFrames;
        int ci = clips.Count - 1;
        for (int i = 0; i < clips.Count; i++)
        {
            if (r < clips[i].start + clips[i].frames) { ci = i; break; }
        }
        curClip = ci;
        curFrame = Mathf.Clamp(r - clips[ci].start, 0, clips[ci].frames - 1);
        ApplyPose(clips[ci], curFrame);
        LoadFrameImage(ci, curFrame);
    }

    void ApplyPose(ClipData c, int k)
    {
        Vector3[] P = c.pos[k];
        float[] V = c.vis[k];
        Color cls = KeyColor(c.pred[k]);
        Color dimCls = Dim(cls);
        foreach (int j in BodyJoints)
        {
            jointT[j].position = P[j];
            SetColor(jointMat[j], Color.Lerp(HiddenJoint, SeenJoint, VisF(V[j])));
        }
        foreach (int j in ArmJoints)
        {
            jointT[j].position = P[j];
            SetColor(jointMat[j], ArmGray);
        }
        for (int b = 0; b < bodyBoneT.Length; b++)
        {
            int a = BodyBonePairs[b, 0], e = BodyBonePairs[b, 1];
            PlaceBone(bodyBoneT[b], P[a], P[e], BoneW);
            SetColor(bodyBoneMat[b], Color.Lerp(dimCls, cls, Mathf.Min(VisF(V[a]), VisF(V[e]))));
        }
        for (int b = 0; b < armBoneT.Length; b++)
        {
            PlaceBone(armBoneT[b], P[ArmBonePairs[b, 0]], P[ArmBonePairs[b, 1]], ArmBoneW);
            SetColor(armBoneMat[b], ArmGray);
        }
        Vector3 head = (P[7] + P[8]) * 0.5f;
        headT.position = head;
        float hv = Mathf.Max(V[0], Mathf.Max(V[7], V[8]));
        SetColor(headMat, Color.Lerp(HiddenJoint, SeenJoint, VisF(hv)));
        Vector3 shoulder = (P[11] + P[12]) * 0.5f;
        PlaceBone(neckT, shoulder, head, BoneW);
        SetColor(neckMat, Color.Lerp(dimCls, cls, Mathf.Min(VisF(V[11]), VisF(V[12]))));

        // 폰: 카메라 좌표에서 폰은 몸 앞(-z)에 있었다. 몸을 yaw만큼 돌렸으니 폰도 같이 돌린 방향에 둔다.
        float th = c.camYaw[k] * Mathf.Deg2Rad;
        Vector3 dir = new Vector3(-Mathf.Sin(th), 0f, -Mathf.Cos(th));
        Vector3 hip = (P[23] + P[24]) * 0.5f;
        Vector3 ph = new Vector3(hip.x, 0f, hip.z) + dir * phoneDistance + Vector3.up * phoneHeight;
        phoneT.position = ph;
        phoneT.rotation = Quaternion.LookRotation(-dir, Vector3.up);
        sightLine.SetPosition(0, ph);
        sightLine.SetPosition(1, hip);
    }

    void LoadFrameImage(int ci, int k)
    {
        if (ci == loadedClip && k == loadedFrame) return;
        loadedClip = ci;
        loadedFrame = k;
        frameOk = false;
        ClipData c = clips[ci];
        if (!c.hasFrames) return;
        string path = Path.Combine(dataDir, "frames", "clip" + c.number, k.ToString("00000") + ".jpg");
        if (!File.Exists(path)) return;
        try
        {
            frameOk = frameTex.LoadImage(File.ReadAllBytes(path));
        }
        catch (Exception e)
        {
            Debug.LogWarning("[HomeWorkout] 프레임 그림을 못 읽음: " + path + " (" + e.Message + ")");
        }
    }

    // ================================================================== 재생과 조작
    void Update()
    {
        if (!ready || recording) return;
        HandleKeys();
        HandleMouse();
        if (playing)
        {
            clock += Time.deltaTime * speed;
            int g = Mathf.FloorToInt(clock * Fps);
            if (g >= totalFrames)
            {
                clock = 0f;
                g = 0;
            }
            if (g != globalFrame) SetGlobalFrame(g);
        }
        UpdateCamera();
    }

    void Seek(int g)
    {
        SetGlobalFrame(g);
        clock = globalFrame / (float)Fps;
    }

    void NextClip()
    {
        if (inTitle) Seek(titleFrames);
        else Seek(titleFrames + clips[(curClip + 1) % clips.Count].start);
    }

    void PrevClip()
    {
        if (inTitle) return;
        int target = curFrame > 15 ? curClip : Mathf.Max(0, curClip - 1);
        Seek(titleFrames + clips[target].start);
    }

    void UpdateCamera()
    {
        if (cam == null) return;
        float t = Mathf.Max(0, globalFrame) / (float)Fps;
        float orbit = autoOrbit ? orbitAmplitude * Mathf.Sin(2f * Mathf.PI * t / Mathf.Max(1f, orbitPeriod)) : 0f;
        Quaternion rot = Quaternion.Euler(Mathf.Clamp(camPitch + userPitch, -10f, 80f), baseYaw + userYaw + orbit, 0f);
        Vector3 pivot = new Vector3(0f, pivotHeight, 0f);
        cam.transform.position = pivot + rot * new Vector3(0f, 0f, -camDistance * zoom);
        cam.transform.LookAt(pivot);
    }

    void HandleKeys()
    {
        if (KeyDown(KeyCode.Space)) playing = !playing;
        if (KeyDown(KeyCode.RightArrow)) { playing = false; Seek(globalFrame + 1); }
        if (KeyDown(KeyCode.LeftArrow)) { playing = false; Seek(globalFrame - 1); }
        if (KeyDown(KeyCode.UpArrow)) speed = Mathf.Clamp(speed * 2f, 0.125f, 4f);
        if (KeyDown(KeyCode.DownArrow)) speed = Mathf.Clamp(speed * 0.5f, 0.125f, 4f);
        if (KeyDown(KeyCode.N)) NextClip();
        if (KeyDown(KeyCode.P)) PrevClip();
        if (KeyDown(KeyCode.R)) Seek(0);
        if (KeyDown(KeyCode.O)) autoOrbit = !autoOrbit;
    }

    void HandleMouse()
    {
        if (RightMouseHeld())
        {
            Vector2 d = MouseDelta();
            userYaw += d.x * 3f;
            userPitch -= d.y * 3f;
        }
        float wheel = ScrollDelta();
        if (Mathf.Abs(wheel) > 1e-4f) zoom = Mathf.Clamp(zoom * (1f - wheel * 2f), 0.4f, 3f);
    }

    // 옛 Input Manager / 새 Input System 둘 다 (과제 3 뷰어와 같은 방식)
    static bool KeyDown(KeyCode k)
    {
#if ENABLE_LEGACY_INPUT_MANAGER
        return Input.GetKeyDown(k);
#elif ENABLE_INPUT_SYSTEM
        Keyboard kb = Keyboard.current;
        if (kb == null) return false;
        switch (k)
        {
            case KeyCode.Space: return kb.spaceKey.wasPressedThisFrame;
            case KeyCode.RightArrow: return kb.rightArrowKey.wasPressedThisFrame;
            case KeyCode.LeftArrow: return kb.leftArrowKey.wasPressedThisFrame;
            case KeyCode.UpArrow: return kb.upArrowKey.wasPressedThisFrame;
            case KeyCode.DownArrow: return kb.downArrowKey.wasPressedThisFrame;
            case KeyCode.N: return kb.nKey.wasPressedThisFrame;
            case KeyCode.P: return kb.pKey.wasPressedThisFrame;
            case KeyCode.R: return kb.rKey.wasPressedThisFrame;
            case KeyCode.O: return kb.oKey.wasPressedThisFrame;
            default: return false;
        }
#else
        return false;
#endif
    }

    static bool RightMouseHeld()
    {
#if ENABLE_LEGACY_INPUT_MANAGER
        return Input.GetMouseButton(1);
#elif ENABLE_INPUT_SYSTEM
        return Mouse.current != null && Mouse.current.rightButton.isPressed;
#else
        return false;
#endif
    }

    static Vector2 MouseDelta()
    {
#if ENABLE_LEGACY_INPUT_MANAGER
        return new Vector2(Input.GetAxis("Mouse X"), Input.GetAxis("Mouse Y"));
#elif ENABLE_INPUT_SYSTEM
        return Mouse.current != null ? Mouse.current.delta.ReadValue() * 0.1f : Vector2.zero;
#else
        return Vector2.zero;
#endif
    }

    static float ScrollDelta()
    {
#if ENABLE_LEGACY_INPUT_MANAGER
        return Input.GetAxis("Mouse ScrollWheel");
#elif ENABLE_INPUT_SYSTEM
        return Mouse.current != null ? Mouse.current.scroll.ReadValue().y / 1200f : 0f;
#else
        return 0f;
#endif
    }

    // ================================================================== 화면 위 글자 (1920x1080 기준으로 그리고 창 크기에 맞춰 늘림)
    void MakeStyles()
    {
        if (sCaption != null) return;
        uiFont = Font.CreateDynamicFontFromOSFont(new[] { "Segoe UI", "Malgun Gothic", "Arial" }, 32);
        sCaption = Style(22, FontStyle.Normal, TextAnchor.MiddleLeft);
        sLabel = Style(20, FontStyle.Normal, TextAnchor.MiddleLeft);
        sBig = Style(64, FontStyle.Bold, TextAnchor.MiddleLeft);
        sAnswer = Style(30, FontStyle.Bold, TextAnchor.MiddleLeft);
        sBadge = Style(34, FontStyle.Bold, TextAnchor.MiddleCenter);
        sPct = Style(20, FontStyle.Normal, TextAnchor.MiddleRight);
        sTitle = Style(60, FontStyle.Bold, TextAnchor.MiddleCenter);
        sTitleClass = Style(66, FontStyle.Bold, TextAnchor.MiddleCenter);
        sTitleLine = Style(28, FontStyle.Normal, TextAnchor.MiddleCenter);
        sCenter = Style(24, FontStyle.Normal, TextAnchor.MiddleCenter);
        sHelp = Style(17, FontStyle.Normal, TextAnchor.MiddleLeft);
        sTag = Style(18, FontStyle.Bold, TextAnchor.MiddleLeft);
    }

    GUIStyle Style(int size, FontStyle fs, TextAnchor anchor)
    {
        GUIStyle s = new GUIStyle(GUI.skin.label);
        if (uiFont != null) s.font = uiFont;
        s.fontSize = size;
        s.fontStyle = fs;
        s.alignment = anchor;
        s.wordWrap = false;
        s.clipping = TextClipping.Overflow;
        s.richText = false;
        s.padding = new RectOffset(0, 0, 0, 0);
        s.margin = new RectOffset(0, 0, 0, 0);
        return s;
    }

    static void Fill(Rect r, Color c)
    {
        Color old = GUI.color;
        GUI.color = c;
        GUI.DrawTexture(r, Texture2D.whiteTexture);
        GUI.color = old;
    }

    static void Text(Rect r, string s, GUIStyle st, Color c)
    {
        st.normal.textColor = c;
        GUI.Label(r, s, st);
    }

    void OnGUI()
    {
        MakeStyles();
        Matrix4x4 old = GUI.matrix;
        GUI.matrix = Matrix4x4.TRS(Vector3.zero, Quaternion.identity,
            new Vector3(Screen.width / (float)OutW, Screen.height / (float)OutH, 1f));
        if (!ready)
        {
            Fill(new Rect(0, 0, OutW, OutH), BgPanel);
            sCenter.wordWrap = true;
            Text(new Rect(260, 380, 1400, 320), "HomeWorkout 데모 화면\n\n" + loadError, sCenter, TextMain);
            sCenter.wordWrap = false;
        }
        else if (inTitle) DrawTitle();
        else DrawClip(clips[curClip], curFrame);
        GUI.matrix = old;
    }

    void DrawTitle()
    {
        Fill(new Rect(0, 0, OutW, OutH), new Color32(24, 24, 24, 255));
        Text(new Rect(0, 250, OutW, 80), "HOME WORKOUT RECOGNITION", sTitle, TextMain);
        for (int r = 0; r < classKeys.Count; r++)
            Text(new Rect(0, 370 + r * 84, OutW, 80), ClassName(classKeys[r]), sTitleClass, KeyColor(classKeys[r]));
        float y = 370 + classKeys.Count * 84 + 70;
        Text(new Rect(0, y, OutW, 40), "All clips: videos never used for training", sTitleLine, new Color32(215, 215, 215, 255));
        Text(new Rect(0, y + 50, OutW, 40), "PREDICTION = model output     ANSWER = true exercise", sTitleLine, new Color32(215, 215, 215, 255));
        Text(new Rect(0, y + 100, OutW, 40), "Red frame = wrong", sTitleLine, LightRed);
        Text(new Rect(0, y + 150, OutW, 40), "Left: camera video     Right: 3D pose rendered in Unity", sTitleLine, new Color32(215, 215, 215, 255));
    }

    void DrawClip(ClipData c, int k)
    {
        // ---- 왼쪽: 원본 영상
        Rect vr = new Rect(0, 0, VideoW, OutH);
        if (frameOk) GUI.DrawTexture(vr, frameTex, ScaleMode.ScaleToFit, false);
        else
        {
            Fill(vr, BgPanel);
            sCenter.wordWrap = true;
            Text(new Rect(40, 480, VideoW - 80, 120), "camera video not available\n(run p10_unity_export.py with the video files)", sCenter, TextDim);
            sCenter.wordWrap = false;
        }
        Tag(new Rect(14, 14, 0, 34), "CAMERA VIDEO");

        // ---- 위: 예측 · 정답 · 판정 · 확률
        Fill(new Rect(VideoW, 0, OutW - VideoW, 250), HudBox);
        Text(new Rect(628, 8, 1270, 34), c.caption, sCaption, new Color32(212, 212, 212, 255));
        Text(new Rect(628, 46, 400, 28), "PREDICTION", sLabel, TextDim);
        string pt = c.predText[k] ?? "";
        sBig.fontSize = pt.Length <= 12 ? 64 : 52;
        Text(new Rect(626, 74, 640, 80), pt, sBig, KeyColor(c.pred[k]));
        Text(new Rect(628, 168, 120, 40), "ANSWER", sLabel, TextDim);
        Text(new Rect(742, 166, 540, 44), c.answerText[k] ?? "", sAnswer, TextMain);

        string st = c.status[k] ?? "";
        Rect badge = new Rect(1576, 50, 318, 64);
        Fill(badge, StatusColor(st));
        Text(badge, st, sBadge, Color.white);
        float[] p = c.probs[k];
        for (int r = 0; r < classKeys.Count; r++)
        {
            float y = 132 + r * 38;
            Text(new Rect(1290, y, 210, 30), ClassName(classKeys[r]), sLabel, new Color32(230, 230, 230, 255));
            Rect bar = new Rect(1478, y + 4, 330, 24);
            Fill(bar, new Color32(70, 70, 70, 255));
            if (p != null && r < p.Length && !float.IsNaN(p[r]))
            {
                Fill(new Rect(bar.x, bar.y, bar.width * Mathf.Clamp01(p[r]), bar.height), KeyColor(classKeys[r]));
                Text(new Rect(1812, y, 82, 30), Mathf.RoundToInt(p[r] * 100f) + "%", sPct, new Color32(230, 230, 230, 255));
            }
        }

        // ---- 3D 칸 표시
        Tag(new Rect(622, 262, 0, 34), "3D POSE (MediaPipe)");
        DrawPhoneLabel();
        DrawLegend();

        // ---- 아래: 정답 줄, 예측 줄, 틀린 곳, 지금 위치
        Fill(new Rect(VideoW, 940, OutW - VideoW, 140), HudBox);
        Text(new Rect(628, 952, 130, 30), "ANSWER", sLabel, new Color32(210, 210, 210, 255));
        GUI.DrawTexture(new Rect(StripX, 954, StripW, 26), c.stripAnswer, ScaleMode.StretchToFill, true);
        Text(new Rect(628, 988, 130, 30), "PRED", sLabel, new Color32(210, 210, 210, 255));
        GUI.DrawTexture(new Rect(StripX, 990, StripW, 26), c.stripPred, ScaleMode.StretchToFill, true);
        GUI.DrawTexture(new Rect(StripX, 1022, StripW, 8), c.stripWrong, ScaleMode.StretchToFill, true);
        float cx = StripX + StripW * k / Mathf.Max(1, c.frames - 1);
        Fill(new Rect(cx - 1.5f, 946, 3, 90), Color.white);
        Text(new Rect(628, 1042, 130, 30), c.timeS[k].ToString("0.0", Inv) + " s", sLabel, new Color32(210, 210, 210, 255));
        Text(new Rect(StripX, 1042, 400, 30), "red mark = wrong", sLabel, LightRed);

        if (!recording)
        {
            Fill(new Rect(0, 1046, VideoW, 34), new Color(0f, 0f, 0f, 0.55f));
            Text(new Rect(10, 1046, VideoW - 20, 34),
                "Space play · ←/→ frame · N/P clip · ↑/↓ speed · O orbit · right-drag rotate · wheel zoom", sHelp, TextDim);
        }

        // ---- 틀린 프레임: 화면 전체에 빨간 테두리 (OpenCV 데모와 같음)
        if (st == "WRONG")
        {
            const float b = 12f;
            Fill(new Rect(0, 0, OutW, b), WrongRed);
            Fill(new Rect(0, OutH - b, OutW, b), WrongRed);
            Fill(new Rect(0, 0, b, OutH), WrongRed);
            Fill(new Rect(OutW - b, 0, b, OutH), WrongRed);
        }
    }

    // 어두운 바탕 위의 작은 이름표 (폭 0이면 글자 길이에 맞춤)
    void Tag(Rect r, string s)
    {
        Vector2 size = sTag.CalcSize(new GUIContent(s));
        float w = r.width > 0 ? r.width : size.x + 24f;
        Fill(new Rect(r.x, r.y, w, r.height), new Color(0f, 0f, 0f, 0.6f));
        Text(new Rect(r.x + 12, r.y, w - 12, r.height), s, sTag, new Color32(225, 225, 225, 255));
    }

    void DrawPhoneLabel()
    {
        if (cam == null || phoneT == null) return;
        Vector3 sp = cam.WorldToScreenPoint(phoneT.position + Vector3.up * 0.27f);
        if (sp.z <= 0f) return;
        float x = sp.x * OutW / Screen.width;
        float y = (Screen.height - sp.y) * OutH / Screen.height;
        if (x < VideoW + 40f || x > OutW - 40f || y < 300f || y > 880f) return;
        Rect r = new Rect(x - 60, y - 16, 120, 30);
        sCenter.fontStyle = FontStyle.Bold;
        sCenter.fontSize = 20;
        Text(r, "PHONE", sCenter, PhoneColor);
        sCenter.fontStyle = FontStyle.Normal;
        sCenter.fontSize = 24;
    }

    void DrawLegend()
    {
        float x = 628f, y = 896f, h = 32f;
        Fill(new Rect(VideoW + 8, y - 4, OutW - VideoW - 16, h + 8), new Color(0f, 0f, 0f, 0.45f));
        x = LegendItem(x, y, h, SeenJoint, "seen by camera");
        x = LegendItem(x, y, h, HiddenJoint, "hidden from camera");
        Color[] cls = new Color[classKeys.Count];
        for (int i = 0; i < cls.Length; i++) cls[i] = KeyColor(classKeys[i]);
        x = LegendItem(x, y, h, cls, "body color = prediction");
        LegendItem(x, y, h, PhoneColor, "phone (where it was filmed)");
    }

    float LegendItem(float x, float y, float h, Color c, string label)
    {
        return LegendItem(x, y, h, new[] { c }, label);
    }

    float LegendItem(float x, float y, float h, Color[] cs, string label)
    {
        for (int i = 0; i < cs.Length; i++)
        {
            Fill(new Rect(x + i * 20 - 1, y + 8, 18, 18), new Color(0.72f, 0.72f, 0.76f, 1f));  // 어두운 색도 보이게 테두리
            Fill(new Rect(x + i * 20, y + 9, 16, 16), cs[i]);
        }
        x += cs.Length * 20 + 4;
        Vector2 size = sHelp.CalcSize(new GUIContent(label));
        Text(new Rect(x, y, size.x + 4, h), label, sHelp, new Color32(215, 215, 215, 255));
        return x + size.x + 30;
    }

    // ================================================================== 녹화 (편집기에서만)
#if UNITY_EDITOR
    // Game 창 해상도를 1920x1080으로 맞춘다 (Unity 2022.2+의 PlayModeWindow, 없으면 false)
    public static bool TrySetGameViewSize(int w, int h)
    {
        try
        {
            Type t = typeof(EditorWindow).Assembly.GetType("UnityEditor.PlayModeWindow");
            if (t == null) return false;
            MethodInfo m = t.GetMethod("SetCustomRenderingResolution", BindingFlags.Public | BindingFlags.Static);
            if (m == null) return false;
            ParameterInfo[] ps = m.GetParameters();
            object[] args = new object[ps.Length];
            for (int i = 0; i < ps.Length; i++)
            {
                Type pt = ps[i].ParameterType;
                if (pt == typeof(string)) args[i] = "HomeWorkout 1080p";
                else if (pt == typeof(uint)) args[i] = (uint)(i == 0 ? w : h);
                else if (pt == typeof(int)) args[i] = i == 0 ? w : h;
                else return false;
            }
            m.Invoke(null, args);
            return true;
        }
        catch (Exception e)
        {
            Debug.LogWarning("[HomeWorkout] Game 창 해상도를 자동으로 못 바꿨어: " + e.Message);
            return false;
        }
    }

    string ResolveOutputPath()
    {
        if (!string.IsNullOrEmpty(outputFile)) return Path.GetFullPath(outputFile);
        return Path.GetFullPath(Path.Combine(dataDir, "..", "demo_unity.mp4"));
    }

    IEnumerator RecordRoutine()
    {
        recording = true;
        playing = false;
        TrySetGameViewSize(OutW, OutH);
        for (int i = 0; i < 10; i++) yield return null;  // 창 크기가 바뀔 시간
        if (Screen.width != OutW || Screen.height != OutH)
            Debug.LogWarning($"[HomeWorkout] Game 창 해상도가 {Screen.width}x{Screen.height}야. 1920x1080으로 늘려서 녹화해. " +
                             "글자를 또렷하게 하려면 Game 창 위쪽 해상도 목록에서 1920x1080을 고르고 다시 녹화해 줘.");

        string path = ResolveOutputPath();
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        VideoTrackAttributes attr = new VideoTrackAttributes
        {
            frameRate = new MediaRational(Fps),
            width = (uint)OutW,
            height = (uint)OutH,
            includeAlpha = false,
            bitRateMode = VideoBitrateMode.High
        };
        encoder = new MediaEncoder(path, attr);
        outTex = new Texture2D(OutW, OutH, TextureFormat.RGBA32, false);
        float t0 = Time.realtimeSinceStartup;
        Debug.Log($"[HomeWorkout] 녹화 시작: {totalFrames}프레임 → {path}");
        for (int g = 0; g < totalFrames; g++)
        {
            SetGlobalFrame(g);
            UpdateCamera();
            yield return new WaitForEndOfFrame();
            Capture(outTex);
            encoder.AddFrame(outTex);
            if (g % 300 == 0) Debug.Log($"[HomeWorkout] 녹화 중 {g}/{totalFrames}");
        }
        encoder.Dispose();
        encoder = null;
        recording = false;
        Debug.Log($"[HomeWorkout] 녹화 끝: {path} ({totalFrames}프레임 = {totalFrames / (float)Fps:0.0}초, " +
                  $"걸린 시간 {Time.realtimeSinceStartup - t0:0}초)");
        EditorUtility.RevealInFinder(path);
        EditorApplication.isPlaying = false;
    }
#endif

    // 화면(Game 창)을 1920x1080 그림으로 읽는다. 크기가 다르거나 뒤집기를 켜면 한 번 늘려서(또는 뒤집어서) 읽는다.
    void Capture(Texture2D dst)
    {
        int sw = Screen.width, sh = Screen.height;
        if (sw == OutW && sh == OutH && !flipVertical)
        {
            dst.ReadPixels(new Rect(0, 0, OutW, OutH), 0, 0, false);
            dst.Apply(false);
            return;
        }
        if (screenTex == null || screenTex.width != sw || screenTex.height != sh)
        {
            if (screenTex != null) Destroy(screenTex);
            screenTex = new Texture2D(sw, sh, TextureFormat.RGBA32, false);
        }
        screenTex.ReadPixels(new Rect(0, 0, sw, sh), 0, 0, false);
        screenTex.Apply(false);
        RenderTexture rt = RenderTexture.GetTemporary(OutW, OutH, 0, RenderTextureFormat.ARGB32);
        if (flipVertical) Graphics.Blit(screenTex, rt, new Vector2(1f, -1f), new Vector2(0f, 1f));
        else Graphics.Blit(screenTex, rt);
        RenderTexture prev = RenderTexture.active;
        RenderTexture.active = rt;
        dst.ReadPixels(new Rect(0, 0, OutW, OutH), 0, 0, false);
        dst.Apply(false);
        RenderTexture.active = prev;
        RenderTexture.ReleaseTemporary(rt);
    }
}
