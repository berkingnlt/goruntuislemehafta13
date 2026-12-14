// ============================================================================
//  Görüntü İşleme - Şablon Eşleştirme (Template Matching) Ödevi
//  Dosya : goruntuislemehafta13.cpp          Dil : C++ (C++14 ve ustu) / OpenCV 4.x - 5.x
//
//  Görev 1 : fikstur_A.png üzerinde sablon_parca.png'yi 6 yöntemle ara, minMaxLoc ile işaretle
//  Görev 2 : TM_CCOEFF_NORMED + eşik + cv::dnn::NMSBoxes ile fikstür doluluk kontrolü (A ve B)
//  Görev 3 : my_ssd / my_ncc (kendi yazdığımız) ile OpenCV sonuçlarının karşılaştırılması
//  Görev 4 : Videoda parça sayımı (x = 480 çizgisi, soldan sağa) + çıktı videosu
//  Görev 5 : Zor videoda eşik analizi (0,5 - 0,9) + fikstür şablonunun videoda denenmesi
//
//  Gerekli dosyalar proje klasöründe (.vcxproj ile aynı yerde) bulunmalıdır:
//    fikstur_A.png, fikstur_B.png, sablon_parca.png, sablon_konveyor.png,
//    konveyor_kolay.mp4, konveyor_zor.mp4 ve dört adet *_dogru_cevap.json
//
//  Derleme: Release | x64 önerilir (Görev 3'teki elle yazılmış döngüler Debug'da çok yavaştır).
//  Proje ayarı (.vcxproj'da yapıldı): Include -> C:\opencv\build\include, Lib -> C:\opencv\build\x64\vc16\lib,
//               Bağımlılık -> opencv_world500.lib (Release) / opencv_world500d.lib (Debug)
// ============================================================================

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cv;

// ----------------------------------------------------------------------------
//  Genel ayarlar
// ----------------------------------------------------------------------------
#ifdef PENCERESIZ_TEST
static const bool PENCERE_GOSTER = false;
#else
static const bool PENCERE_GOSTER = true;     // false yaparsanız pencere açılmaz, sadece dosyalar yazılır
#endif
static const bool VIDEO_PENCERE  = true;     // video işlenirken canlı pencere
static const int  SAYIM_CIZGISI_X = 480;     // Görev 4: sayım çizgisi
static const float VIDEO_ESIGI    = 0.80f;   // Görev 4 için seçilen eşik (Görev 5 analizi bunu doğrular)
static const float FIKSTUR_ESIK_DUSUK  = 0.60f;
static const float FIKSTUR_ESIK_YUKSEK = 0.80f;
static const float NMS_ESIGI = 0.30f;        // NMSBoxes IoU eşiği

static std::string g_klasor;                 // veri dosyalarının bulunduğu klasör (sonu / ile biter veya boştur)

// Dosyayı çalışma klasöründe ya da birkaç üst klasörde arar
static std::string yol(const std::string& ad)
{
    const char* adaylar[] = { "", "../", "../../", "../../../", "../goruntuislemehafta13/",
                              "../../goruntuislemehafta13/", "../../../goruntuislemehafta13/" };
    for (const char* a : adaylar) {
        std::ifstream f(std::string(a) + ad, std::ios::binary);
        if (f.good()) return std::string(a) + ad;
    }
    return ad;   // bulunamadıysa açma hatası kullanıcıya anlaşılır şekilde bildirilir
}
static std::string cikti(const std::string& ad) { return g_klasor + ad; }

static Mat gri_oku(const std::string& ad)
{
    Mat m = imread(yol(ad), IMREAD_GRAYSCALE);
    if (m.empty()) throw std::runtime_error("Dosya acilamadi: " + ad + "  (dosya proje klasorunde mi?)");
    return m;
}
static Mat renkli_oku(const std::string& ad)
{
    Mat m = imread(yol(ad), IMREAD_COLOR);
    if (m.empty()) throw std::runtime_error("Dosya acilamadi: " + ad + "  (dosya proje klasorunde mi?)");
    return m;
}

static void goster(const std::string& pencere, const Mat& img, int maxG = 1500, int maxY = 850)
{
    if (!PENCERE_GOSTER) return;
    double olcek = std::min(1.0, std::min(static_cast<double>(maxG) / img.cols, static_cast<double>(maxY) / img.rows));
    Mat v;
    if (olcek < 1.0) resize(img, v, Size(), olcek, olcek, INTER_AREA); else v = img;
    imshow(pencere, v);
}
static void tus_bekle()
{
    if (!PENCERE_GOSTER) return;
    std::cout << "   (pencereleri kapatmak ve devam etmek icin bir tusa basin)\n";
    waitKey(0);
    destroyAllWindows();
}
static void baslik(const std::string& s)
{
    std::cout << "\n==============================================================\n"
              << s << "\n==============================================================\n";
}
static std::string f2(double v, int hane = 3)
{
    std::ostringstream o; o << std::fixed << std::setprecision(hane) << v; return o.str();
}

// ----------------------------------------------------------------------------
//  JSON okuma (OpenCV FileStorage JSON'u destekler)
// ----------------------------------------------------------------------------
struct CepGT {
    int satir = 0, sutun = 0;
    Point2d merkez;
    std::string durum;          // "dolu", "bos", "kusurlu"
    bool aciVar = false;
    double aci = 0.0;
};
struct FiksturGT {
    int cepSayisi = 0, doluDogruYonlu = 0;
    std::vector<CepGT> cepler;
};
static FiksturGT fikstur_gt_oku(const std::string& ad)
{
    FileStorage fs(yol(ad), FileStorage::READ);
    if (!fs.isOpened()) throw std::runtime_error("JSON acilamadi: " + ad);
    FiksturGT g;
    g.cepSayisi = static_cast<int>(fs["cep_sayisi"]);
    g.doluDogruYonlu = static_cast<int>(fs["dolu_dogru_yonlu"]);
    FileNode cepler = fs["cepler"];
    for (FileNodeIterator it = cepler.begin(); it != cepler.end(); ++it) {
        FileNode n = *it;
        CepGT c;
        c.satir = static_cast<int>(n["satir"]);
        c.sutun = static_cast<int>(n["sutun"]);
        FileNode m = n["merkez_xy"];
        c.merkez = Point2d(static_cast<double>(m[0]), static_cast<double>(m[1]));
        c.durum = static_cast<std::string>(n["durum"]);
        FileNode a = n["aci_derece"];
        c.aciVar = !a.empty();
        c.aci = c.aciVar ? static_cast<double>(a) : 0.0;
        g.cepler.push_back(c);
    }
    return g;
}

struct VideoGT {
    int hedef = 0, diger = 0, kareSayisi = 0;
    std::vector<std::pair<int, std::string>> gecisler;   // (kare, tur)
};
static VideoGT video_gt_oku(const std::string& ad)
{
    FileStorage fs(yol(ad), FileStorage::READ);
    if (!fs.isOpened()) throw std::runtime_error("JSON acilamadi: " + ad);
    VideoGT g;
    g.hedef = static_cast<int>(fs["cizgiyi_gecen_hedef_parca"]);
    g.diger = static_cast<int>(fs["cizgiyi_gecen_diger_parca"]);
    g.kareSayisi = static_cast<int>(fs["kare_sayisi"]);
    FileNode ge = fs["gecisler"];
    for (FileNodeIterator it = ge.begin(); it != ge.end(); ++it) {
        FileNode n = *it;
        g.gecisler.emplace_back(static_cast<int>(n["kare"]), static_cast<std::string>(n["tur"]));
    }
    return g;
}

// ----------------------------------------------------------------------------
//  Şablon eşleştirme + eşik + NMS (Görev 2, 4, 5 ortak çekirdek)
// ----------------------------------------------------------------------------
struct Tespit { Rect kutu; float skor; };
struct Aday   { int x, y; float skor; };

// TM_CCOEFF_NORMED skor haritası
static Mat skor_haritasi(const Mat& gri, const Mat& sablon)
{
    Mat sonuc;
    matchTemplate(gri, sablon, sonuc, TM_CCOEFF_NORMED);
    patchNaNs(sonuc, 0.0);          // tamamen düz bölgelerde NaN çıkabilir
    return sonuc;
}

// Skor haritasındaki yerel tepeler (5x5 komşulukta en büyük) ve skor >= altSinir olanlar.
// Böylece NMSBoxes'a binlerce çakışan aday yerine yalnızca tepeler gider.
static std::vector<Aday> yerel_tepeler(const Mat& sonuc, float altSinir)
{
    Mat genis;
    dilate(sonuc, genis, getStructuringElement(MORPH_RECT, Size(5, 5)));
    std::vector<Aday> out;
    for (int y = 0; y < sonuc.rows; ++y) {
        const float* p = sonuc.ptr<float>(y);
        const float* d = genis.ptr<float>(y);
        for (int x = 0; x < sonuc.cols; ++x)
            if (p[x] >= altSinir && p[x] == d[x]) out.push_back({ x, y, p[x] });
    }
    return out;
}

// Eşik uygula + cv::dnn::NMSBoxes
static std::vector<Tespit> nms_uygula(const std::vector<Aday>& adaylar, Size sablonBoyut, float esik)
{
    std::vector<Rect> kutular;
    std::vector<float> skorlar;
    for (const Aday& a : adaylar)
        if (a.skor >= esik) {
            kutular.emplace_back(a.x, a.y, sablonBoyut.width, sablonBoyut.height);
            skorlar.push_back(a.skor);
        }
    std::vector<Tespit> out;
    if (kutular.empty()) return out;
    std::vector<int> idx;
    dnn::NMSBoxes(kutular, skorlar, esik, NMS_ESIGI, idx);
    for (int i : idx) out.push_back({ kutular[static_cast<size_t>(i)], skorlar[static_cast<size_t>(i)] });
    return out;
}
static std::vector<Tespit> parcalari_bul(const Mat& gri, const Mat& sablon, float esik)
{
    return nms_uygula(yerel_tepeler(skor_haritasi(gri, sablon), esik), sablon.size(), esik);
}
static Point2f kutu_merkezi(const Rect& r) { return Point2f(r.x + r.width / 2.0f, r.y + r.height / 2.0f); }

// ============================================================================
//  GÖREV 1 - Fikstürde tek parça bulma (6 yöntem)
// ============================================================================
struct Yontem { int kod; const char* ad; bool kucukIyi; };
static const Yontem YONTEMLER[6] = {
    { TM_SQDIFF,        "TM_SQDIFF",        true  },
    { TM_SQDIFF_NORMED, "TM_SQDIFF_NORMED", true  },
    { TM_CCORR,         "TM_CCORR",         false },
    { TM_CCORR_NORMED,  "TM_CCORR_NORMED",  false },
    { TM_CCOEFF,        "TM_CCOEFF",        false },
    { TM_CCOEFF_NORMED, "TM_CCOEFF_NORMED", false }
};

// merkez (x,y) için JSON'daki en yakın cebi bulur (en fazla 'tol' piksel uzaklıkta)
static const CepGT* en_yakin_cep(const FiksturGT& gt, Point2f p, float tol)
{
    const CepGT* en = nullptr;
    float eniyi = tol;
    for (const CepGT& c : gt.cepler) {
        float d = static_cast<float>(std::hypot(c.merkez.x - p.x, c.merkez.y - p.y));
        if (d <= eniyi) { eniyi = d; en = &c; }
    }
    return en;
}
static std::string cep_aciklama(const CepGT* c)
{
    if (!c) return "hicbir cep degil (arka plan)";
    std::string s = "cep(" + std::to_string(c->satir) + "," + std::to_string(c->sutun) + ") durum=" + c->durum;
    if (c->aciVar) s += ", aci=" + f2(c->aci, 0);
    return s;
}

static void gorev1_yontemler(const std::string& gAd, bool ciz, const Mat& renkliImg, const Mat& gri, const Mat& sablon)
{
    FiksturGT gt = fikstur_gt_oku(gAd == "fikstur_A.png" ? "fikstur_A_dogru_cevap.json" : "fikstur_B_dogru_cevap.json");
    const int yarimW = sablon.cols / 2, yarimH = sablon.rows / 2;
    const Scalar renkler[6] = { Scalar(0, 0, 255), Scalar(0, 128, 255), Scalar(0, 255, 255),
                                Scalar(0, 255, 0), Scalar(255, 255, 0), Scalar(255, 0, 255) };
    std::vector<Mat> paneller;
    Mat konumlar = renkliImg.clone();
    std::cout << std::left;
    for (int i = 0; i < 6; ++i) {
        Mat sonuc;
        matchTemplate(gri, sablon, sonuc, YONTEMLER[i].kod);
        double minD, maxD; Point minK, maxK;
        minMaxLoc(sonuc, &minD, &maxD, &minK, &maxK);
        Point en = YONTEMLER[i].kucukIyi ? minK : maxK;                    // SQDIFF: en küçük, diğerleri: en büyük
        Point2f merkez(static_cast<float>(en.x + yarimW), static_cast<float>(en.y + yarimH));
        const CepGT* cep = en_yakin_cep(gt, merkez, 12.f);
        bool dogru = cep && cep->durum == "dolu" && !cep->aciVar;          // doğru yönde takılmış gerçek bir parça mı?
        std::cout << "  " << std::setw(17) << YONTEMLER[i].ad << " en iyi konum=(" << en.x << "," << en.y << ")"
                  << "  deger=" << std::setw(12) << f2(YONTEMLER[i].kucukIyi ? minD : maxD, 4)
                  << " -> " << cep_aciklama(cep) << "   [" << (dogru ? "DOGRU" : "YANLIS") << "]\n";

        if (ciz) {
            // skor haritasını 0-255'e ölçekle; SQDIFF'te küçük = iyi olduğu için ters çevir (parlak = iyi eşleşme)
            Mat n8;
            normalize(sonuc, n8, 0, 255, NORM_MINMAX, CV_8U);
            if (YONTEMLER[i].kucukIyi) n8 = 255 - n8;
            Mat renk;
            applyColorMap(n8, renk, COLORMAP_JET);
            Mat panel = Mat::zeros(gri.size(), CV_8UC3);                   // harita fikstür koordinatlarıyla hizalı
            renk.copyTo(panel(Rect(yarimW, yarimH, renk.cols, renk.rows)));
            circle(panel, Point(merkez), 14, Scalar(255, 255, 255), 2);
            putText(panel, std::string(YONTEMLER[i].ad) + (YONTEMLER[i].kucukIyi ? " (ters)" : ""), Point(10, 28),
                    FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 255, 255), 2);
            paneller.push_back(panel);
            rectangle(konumlar, Rect(en, sablon.size()), renkler[i], 2 + (5 - i) / 2);
            putText(konumlar, std::to_string(i + 1), Point(en.x + 4, en.y + 18), FONT_HERSHEY_SIMPLEX, 0.6, renkler[i], 2);
        }
    }
    if (ciz) {
        Mat satir1, satir2, mozaik;
        hconcat(std::vector<Mat>{ paneller[0], paneller[1], paneller[2] }, satir1);
        hconcat(std::vector<Mat>{ paneller[3], paneller[4], paneller[5] }, satir2);
        vconcat(satir1, satir2, mozaik);
        imwrite(cikti("gorev1_skor_haritalari.png"), mozaik);
        imwrite(cikti("gorev1_en_iyi_konumlar.png"), konumlar);
        goster("Gorev 1 - alti skor haritasi (parlak/sicak = iyi eslesme)", mozaik, 1500, 800);
        goster("Gorev 1 - en iyi konumlar (1=SQDIFF ... 6=CCOEFF_NORMED)", konumlar);
    }
}

static void gorev1()
{
    baslik("GOREV 1: fikstur_A.png uzerinde sablon_parca.png - alti yontem");
    Mat renkli = renkli_oku("fikstur_A.png");
    Mat gri = gri_oku("fikstur_A.png"), sablon = gri_oku("sablon_parca.png");
    std::cout << "Goruntu: " << gri.cols << "x" << gri.rows << "  sablon: " << sablon.cols << "x" << sablon.rows << "\n";
    std::cout << "En iyi konum: SQDIFF ailesinde minimum, digerlerinde maksimum (cv::minMaxLoc).\n\n";
    std::cout << "[fikstur_A.png]\n";
    gorev1_yontemler("fikstur_A.png", true, renkli, gri, sablon);
    std::cout << "\n[EK KONTROL - egimli isikli fikstur_B.png, ayni sablonla]\n";
    Mat renkliB = renkli_oku("fikstur_B.png"), griB = gri_oku("fikstur_B.png");
    gorev1_yontemler("fikstur_B.png", false, renkliB, griB, sablon);
    std::cout << "\nKaydedildi: gorev1_skor_haritalari.png, gorev1_en_iyi_konumlar.png\n";
    tus_bekle();
}

// ============================================================================
//  GÖREV 2 - Fikstür doluluk kontrolü
// ============================================================================
enum Sinif { S_DOGRU = 0, S_BOS = 1, S_TERS_EGIK = 2, S_KUSURLU = 3 };
static const char* sinif_adi(Sinif s)
{
    static const char* a[] = { "dogru", "bos", "ters/egik", "kusurlu" };
    return a[s];
}
static Scalar sinif_rengi(Sinif s)
{
    switch (s) {
    case S_DOGRU:     return Scalar(0, 200, 0);
    case S_BOS:       return Scalar(0, 0, 255);
    case S_TERS_EGIK: return Scalar(0, 140, 255);
    default:          return Scalar(255, 0, 255);
    }
}
static Sinif gt_sinifi(const CepGT& c)
{
    if (c.durum == "bos") return S_BOS;
    if (c.durum == "kusurlu") return S_KUSURLU;
    if (c.aciVar && std::fabs(c.aci) > 0.0) return S_TERS_EGIK;
    return S_DOGRU;
}

// Şablonu merkezi etrafında 'aci' derece döndürür (pozitif = saat yönünün tersi)
static Mat sablon_dondur(const Mat& sablon, double aci)
{
    // getRotationMatrix2D OpenCV 5'te imgproc'tan tasindigi icin donme matrisini kendimiz kuruyoruz (ayni formul)
    const double cx = (sablon.cols - 1) / 2.0, cy = (sablon.rows - 1) / 2.0;
    const double rad = aci * CV_PI / 180.0;
    const double a = std::cos(rad), b = std::sin(rad);
    double veri[6] = { a, b, (1.0 - a) * cx - b * cy,
                       -b, a, b * cx + (1.0 - a) * cy };
    Mat M(2, 3, CV_64F, veri);
    Mat d;
    warpAffine(sablon, d, M, sablon.size(), INTER_LINEAR, BORDER_REPLICATE);
    return d;
}

struct AciSonuc { double aci = 0; double skor = -1; double skor0 = -1; };

// Cebin çevresindeki küçük pencerede şablonu 0..359 derece döndürerek en iyi açıyı bulur
static AciSonuc aci_tahmin(const Mat& gri, const Mat& sablon, Point merkez)
{
    const int R = 50;
    Rect roi = Rect(merkez.x - R, merkez.y - R, 2 * R, 2 * R) & Rect(0, 0, gri.cols, gri.rows);
    AciSonuc s;
    if (roi.width < sablon.cols || roi.height < sablon.rows) return s;
    Mat pencere = gri(roi);
    for (int a = 0; a < 360; ++a) {
        Mat sonuc;
        matchTemplate(pencere, sablon_dondur(sablon, a), sonuc, TM_CCOEFF_NORMED);
        patchNaNs(sonuc, 0.0);
        double mx; minMaxLoc(sonuc, nullptr, &mx);
        if (a == 0) s.skor0 = mx;
        if (mx > s.skor) { s.skor = mx; s.aci = a; }
    }
    if (s.aci > 180.0) s.aci -= 360.0;
    return s;
}

static std::vector<double> kumele(std::vector<double> v, double tol)
{
    std::sort(v.begin(), v.end());
    std::vector<double> merkezler;
    if (v.empty()) return merkezler;
    double toplam = v[0]; int n = 1; double onceki = v[0];
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] - onceki > tol) { merkezler.push_back(toplam / n); toplam = 0; n = 0; }
        toplam += v[i]; ++n; onceki = v[i];
    }
    merkezler.push_back(toplam / n);
    return merkezler;
}

// verilen noktaya (en fazla tol piksel) yakın tespit varsa skorunu, yoksa -1 döndürür
static float yakin_skor(const std::vector<Tespit>& d, Point2f p, float tol)
{
    float en = -1.f;
    for (const Tespit& t : d) {
        Point2f m = kutu_merkezi(t.kutu);
        if (std::hypot(m.x - p.x, m.y - p.y) <= tol && t.skor > en) en = t.skor;
    }
    return en;
}

struct CepSonuc {
    int satir = 0, sutun = 0;
    Point merkez;
    Sinif tahmin = S_BOS;
    double aci = 0, skor = 0, skor0 = 0;
    float skor06 = -1.f, skor08 = -1.f;
};

static void fikstur_analiz(const std::string& gorselAd, const std::string& jsonAd, const std::string& etiket)
{
    std::cout << "\n--------------------------------------------------------------\n"
              << etiket << "\n--------------------------------------------------------------\n";
    Mat renkli = renkli_oku(gorselAd), gri = gri_oku(gorselAd), sablon = gri_oku("sablon_parca.png");
    FiksturGT gt = fikstur_gt_oku(jsonAd);

    // 1) TM_CCOEFF_NORMED + eşik + NMSBoxes (iki eşik: 0,6 ve 0,8)
    Mat harita = skor_haritasi(gri, sablon);
    std::vector<Aday> adaylar = yerel_tepeler(harita, FIKSTUR_ESIK_DUSUK);
    std::vector<Tespit> d06 = nms_uygula(adaylar, sablon.size(), FIKSTUR_ESIK_DUSUK);
    std::vector<Tespit> d08 = nms_uygula(adaylar, sablon.size(), FIKSTUR_ESIK_YUKSEK);
    std::cout << "TM_CCOEFF_NORMED + NMSBoxes: esik 0.6 -> " << d06.size() << " parca, esik 0.8 -> " << d08.size() << " parca bulundu\n";

    // 2) Cep ızgarası: 0,6 eşiğiyle bulunan parça merkezlerinin x ve y kümelenmesinden çıkarılır
    std::vector<double> xs, ys;
    for (const Tespit& t : d06) { Point2f m = kutu_merkezi(t.kutu); xs.push_back(m.x); ys.push_back(m.y); }
    std::vector<double> cx = kumele(xs, 30.0), cy = kumele(ys, 30.0);
    int satirN = 0, sutunN = 0;
    for (const CepGT& c : gt.cepler) { satirN = std::max(satirN, c.satir + 1); sutunN = std::max(sutunN, c.sutun + 1); }
    bool izgaraTamam = (static_cast<int>(cx.size()) == sutunN && static_cast<int>(cy.size()) == satirN);
    std::cout << "Bulunan cep izgarasi: " << cy.size() << " satir x " << cx.size() << " sutun"
              << (izgaraTamam ? "" : "  (BEKLENEN " + std::to_string(satirN) + "x" + std::to_string(sutunN) + " - JSON merkezleri kullanilacak)") << "\n";

    // 3) Her cebi sınıflandır
    std::vector<CepSonuc> sonuclar;
    double enBuyukSapma = 0;
    for (const CepGT& g : gt.cepler) {
        CepSonuc r;
        r.satir = g.satir; r.sutun = g.sutun;
        if (izgaraTamam) {
            r.merkez = Point(cvRound(cx[static_cast<size_t>(g.sutun)]), cvRound(cy[static_cast<size_t>(g.satir)]));
            enBuyukSapma = std::max(enBuyukSapma, std::hypot(r.merkez.x - g.merkez.x, r.merkez.y - g.merkez.y));
        } else {
            r.merkez = Point(cvRound(g.merkez.x), cvRound(g.merkez.y));
        }
        Point2f mf(static_cast<float>(r.merkez.x), static_cast<float>(r.merkez.y));
        r.skor06 = yakin_skor(d06, mf, 20.f);
        r.skor08 = yakin_skor(d08, mf, 20.f);
        AciSonuc a = aci_tahmin(gri, sablon, r.merkez);
        r.aci = a.aci; r.skor = a.skor; r.skor0 = a.skor0;
        const double BOS_ESIGI = 0.30;        // hiçbir açıda şablona benzemiyorsa cep boştur
        const double ACI_TOLERANS = 3.0;      // |açı| <= 3 derece "düzgün yönde" sayılır
        if (a.skor < BOS_ESIGI)                                   r.tahmin = S_BOS;
        else if (std::fabs(a.aci) <= ACI_TOLERANS)                r.tahmin = (a.skor >= FIKSTUR_ESIK_YUKSEK) ? S_DOGRU : S_KUSURLU;
        else                                                      r.tahmin = (a.skor >= FIKSTUR_ESIK_YUKSEK) ? S_TERS_EGIK : S_KUSURLU;
        sonuclar.push_back(r);
    }
    if (izgaraTamam) std::cout << "Izgara merkezlerinin JSON'daki merkezlerden en buyuk sapmasi: " << f2(enBuyukSapma, 2) << " piksel\n";

    // 4) Rapor + JSON ile karşılaştırma
    std::cout << "\nCep     | JSON durum          | Bizim sonuc         | skor(0 der) | en iyi aci/skor | >=0.6 | >=0.8 | Uyum\n"
              << "--------+---------------------+---------------------+-------------+-----------------+-------+-------+-----\n";
    int uyum = 0, sayac[4] = { 0, 0, 0, 0 }, aciUyumsuz = 0;
    for (size_t i = 0; i < sonuclar.size(); ++i) {
        const CepSonuc& r = sonuclar[i];
        const CepGT& g = gt.cepler[i];
        Sinif gs = gt_sinifi(g);
        bool ok = (gs == r.tahmin);
        if (ok && gs == S_TERS_EGIK) {
            double fark = std::fabs(std::remainder(r.aci - g.aci, 360.0));   // açı farkı (en fazla 180)
            if (fark > 5.0) { ok = false; ++aciUyumsuz; }
        }
        if (ok) ++uyum;
        ++sayac[r.tahmin];
        std::string js = std::string(sinif_adi(gs)) + (g.aciVar ? " (" + f2(g.aci, 0) + " der)" : "");
        std::string bz = std::string(sinif_adi(r.tahmin)) + (r.tahmin == S_TERS_EGIK ? " (" + f2(r.aci, 0) + " der)" : "");
        std::ostringstream satir;
        satir << " (" << r.satir << "," << r.sutun << ") | " << std::left << std::setw(19) << js << " | " << std::setw(19) << bz
              << " | " << std::setw(11) << f2(r.skor0) << " | " << std::setw(4) << (r.tahmin == S_BOS ? std::string("-") : f2(r.aci, 0)) << "/" << std::setw(10) << f2(r.skor)
              << " | " << std::setw(5) << (r.skor06 >= 0 ? "evet" : "hayir")
              << " | " << std::setw(5) << (r.skor08 >= 0 ? "evet" : "hayir")
              << " | " << (ok ? "[OK]" : "[X]");
        std::cout << satir.str() << "\n";
    }
    std::cout << "\nOZET (bizim sonuc): dogru=" << sayac[S_DOGRU] << "  bos=" << sayac[S_BOS]
              << "  ters/egik=" << sayac[S_TERS_EGIK] << "  kusurlu=" << sayac[S_KUSURLU]
              << "   (toplam " << sonuclar.size() << " cep)\n";
    int gtSay[4] = { 0, 0, 0, 0 };
    for (const CepGT& g : gt.cepler) ++gtSay[gt_sinifi(g)];
    std::cout << "OZET (JSON)       : dogru=" << gtSay[S_DOGRU] << "  bos=" << gtSay[S_BOS]
              << "  ters/egik=" << gtSay[S_TERS_EGIK] << "  kusurlu=" << gtSay[S_KUSURLU]
              << "   (JSON dolu_dogru_yonlu=" << gt.doluDogruYonlu << ")\n";
    std::cout << "JSON ile uyumlu cep sayisi: " << uyum << " / " << sonuclar.size()
              << (aciUyumsuz ? "  (aci tahmini uyusmayan: " + std::to_string(aciUyumsuz) + ")" : "") << "\n";

    // 5) Görselleştirme
    Mat cizim = renkli.clone();
    for (const CepSonuc& r : sonuclar) {
        Rect kt(r.merkez.x - sablon.cols / 2, r.merkez.y - sablon.rows / 2, sablon.cols, sablon.rows);
        rectangle(cizim, kt, sinif_rengi(r.tahmin), 2);
        std::string yazi = (r.tahmin == S_DOGRU) ? "DOGRU" : (r.tahmin == S_BOS) ? "BOS" :
                           (r.tahmin == S_KUSURLU) ? "KUSURLU" : "TERS/EGIK " + f2(r.aci, 0);
        putText(cizim, yazi, Point(kt.x - 2, kt.y - 5), FONT_HERSHEY_SIMPLEX, 0.45, sinif_rengi(r.tahmin), 1);
    }
    std::string dosya = "gorev2_" + etiket.substr(0, etiket.find(' ')) + ".png";
    imwrite(cikti(dosya), cizim);
    goster("Gorev 2 - " + etiket, cizim, 1100, 800);

    // 6) 0,6 ve 0,8 eşiklerinin yan yana karşılaştırması (özellikle fikstur_B için)
    std::cout << "\nEsik karsilastirmasi (" << gorselAd << "):\n";
    std::cout << "   0.6 esiginde " << d06.size() << " parca, 0.8 esiginde " << d08.size() << " parca bulundu.\n";
    bool fark = false;
    for (const CepSonuc& r : sonuclar) {
        if ((r.skor06 >= 0) != (r.skor08 >= 0)) {
            fark = true;
            std::cout << "   cep(" << r.satir << "," << r.sutun << ") sadece 0.6 esiginde parca sayildi (skor " << f2(r.skor06)
                      << "); asil durumu: " << sinif_adi(r.tahmin) << "\n";
        }
        if (r.tahmin == S_TERS_EGIK && r.skor08 >= 0)
            std::cout << "   cep(" << r.satir << "," << r.sutun << ") " << f2(r.aci, 0) << " derece egik oldugu halde 0.8 esiginde de 'bulundu' (skor "
                      << f2(r.skor08) << ") - esik tek basina egikligi yakalayamaz\n";
        if (r.tahmin == S_TERS_EGIK && r.skor06 < 0)
            std::cout << "   cep(" << r.satir << "," << r.sutun << ") " << f2(r.aci, 0) << " derece egik: skor(0 der)=" << f2(r.skor0)
                      << " < 0.6 oldugu icin iki esikte de bulunamadi\n";
    }
    if (!fark) std::cout << "   Iki esik arasinda bulunan parca kumesi ayni.\n";

    Mat k06 = renkli.clone(), k08 = renkli.clone();
    for (const Tespit& t : d06) { rectangle(k06, t.kutu, Scalar(0, 255, 0), 2); putText(k06, f2(t.skor, 2), Point(t.kutu.x, t.kutu.y - 4), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 255, 255), 1); }
    for (const Tespit& t : d08) { rectangle(k08, t.kutu, Scalar(0, 255, 0), 2); putText(k08, f2(t.skor, 2), Point(t.kutu.x, t.kutu.y - 4), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 255, 255), 1); }
    putText(k06, "esik 0.6 : " + std::to_string(d06.size()) + " parca", Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
    putText(k08, "esik 0.8 : " + std::to_string(d08.size()) + " parca", Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
    Mat yanYana; hconcat(k06, k08, yanYana);
    std::string dosya2 = "gorev2_" + etiket.substr(0, etiket.find(' ')) + "_esik_0.6_vs_0.8.png";
    imwrite(cikti(dosya2), yanYana);
    goster("Gorev 2 - esik 0.6 | 0.8 (" + gorselAd + ")", yanYana, 1600, 700);
}

static void gorev2()
{
    baslik("GOREV 2: Fikstur doluluk kontrolu (TM_CCOEFF_NORMED + esik + NMSBoxes)");
    std::cout << "Sinif kurali: hicbir aciyla sablona benzemeyen cep = BOS; en iyi aci ~0 ve skor>=0.8 = DOGRU;\n"
              << "              en iyi aci 0'dan farkli ve skor>=0.8 = TERS/EGIK; skor<0.8 = KUSURLU.\n";
    fikstur_analiz("fikstur_A.png", "fikstur_A_dogru_cevap.json", "fikstur_A (temiz isik)");
    tus_bekle();
    fikstur_analiz("fikstur_B.png", "fikstur_B_dogru_cevap.json", "fikstur_B (egimli isik)");
    tus_bekle();
}

// ============================================================================
//  GÖREV 3 - Kendi eşleştirme fonksiyonlarımız: my_ssd ve my_ncc
// ============================================================================

// my_ssd : R(x,y) = sum_{i,j} ( I(x+i, y+j) - T(i,j) )^2     (OpenCV'de TM_SQDIFF)
static Mat my_ssd(const Mat& goruntu, const Mat& sablon)
{
    CV_Assert(goruntu.type() == CV_8UC1 && sablon.type() == CV_8UC1);
    const int rh = goruntu.rows - sablon.rows + 1, rw = goruntu.cols - sablon.cols + 1;
    CV_Assert(rh > 0 && rw > 0);
    Mat sonuc(rh, rw, CV_32FC1);
    for (int y = 0; y < rh; ++y) {
        float* sp = sonuc.ptr<float>(y);
        for (int x = 0; x < rw; ++x) {
            long long toplam = 0;
            for (int ty = 0; ty < sablon.rows; ++ty) {
                const uchar* g = goruntu.ptr<uchar>(y + ty) + x;
                const uchar* t = sablon.ptr<uchar>(ty);
                for (int tx = 0; tx < sablon.cols; ++tx) {
                    int d = static_cast<int>(g[tx]) - static_cast<int>(t[tx]);
                    toplam += d * d;
                }
            }
            sp[x] = static_cast<float>(toplam);
        }
    }
    return sonuc;
}

// my_ncc : sıfır-ortalamalı normalize çapraz korelasyon  (OpenCV'de TM_CCOEFF_NORMED)
//   R = sum (I - mean(I)) (T - mean(T)) / sqrt( sum (I - mean(I))^2 * sum (T - mean(T))^2 )
static Mat my_ncc(const Mat& goruntu, const Mat& sablon)
{
    CV_Assert(goruntu.type() == CV_8UC1 && sablon.type() == CV_8UC1);
    const int rh = goruntu.rows - sablon.rows + 1, rw = goruntu.cols - sablon.cols + 1;
    CV_Assert(rh > 0 && rw > 0);
    const double N = static_cast<double>(sablon.total());
    Mat tz(sablon.size(), CV_64FC1);                 // T - mean(T)
    double ortT = mean(sablon)[0];
    double tVar = 0;
    for (int y = 0; y < sablon.rows; ++y)
        for (int x = 0; x < sablon.cols; ++x) {
            double v = static_cast<double>(sablon.at<uchar>(y, x)) - ortT;
            tz.at<double>(y, x) = v;
            tVar += v * v;
        }
    Mat sonuc(rh, rw, CV_32FC1);
    for (int y = 0; y < rh; ++y) {
        float* sp = sonuc.ptr<float>(y);
        for (int x = 0; x < rw; ++x) {
            double sI = 0, sI2 = 0, sIT = 0;
            for (int ty = 0; ty < sablon.rows; ++ty) {
                const uchar* g = goruntu.ptr<uchar>(y + ty) + x;
                const double* t = tz.ptr<double>(ty);
                for (int tx = 0; tx < sablon.cols; ++tx) {
                    double v = static_cast<double>(g[tx]);
                    sI += v; sI2 += v * v; sIT += v * t[tx];     // sum(T-meanT)=0 oldugu icin sum (I-meanI)(T-meanT) = sum I*(T-meanT)
                }
            }
            double varI = sI2 - sI * sI / N;                     // sum (I-meanI)^2
            if (varI < 0) varI = 0;
            double payda = std::sqrt(varI * tVar);
            sp[x] = (payda > 1e-9) ? static_cast<float>(sIT / payda) : 0.0f;
        }
    }
    return sonuc;
}

static double ms_olc(const std::chrono::steady_clock::time_point& t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void karsilastir(const std::string& ad, const Mat& benim, const Mat& cvSonuc, double msBenim, double msCv)
{
    Mat fark; absdiff(benim, cvSonuc, fark);
    double maksFark; minMaxLoc(fark, nullptr, &maksFark);
    double cMin, cMax; minMaxLoc(cvSonuc, &cMin, &cMax);
    double aralik = cMax - cMin;
    std::cout << "  " << ad << "\n"
              << "    piksel farki : ortalama |fark| = " << f2(mean(fark)[0], 6) << "   maksimum |fark| = " << f2(maksFark, 6)
              << "   (OpenCV deger araligi " << f2(aralik, 3) << ", maks. bagil fark = " << std::scientific << std::setprecision(2)
              << (aralik > 0 ? maksFark / aralik : 0.0) << std::fixed << ")\n"
              << "    calisma suresi: benim = " << f2(msBenim, 1) << " ms   OpenCV = " << f2(msCv, 2) << " ms   (benim " << f2(msBenim / std::max(msCv, 1e-6), 0) << " kat yavas)\n";
}

// Skor haritasında en iyi 'n' tepeyi (birbirine yakın olmayan) seçer; kaçı gerçekten doğru parça?
static int dogru_tepe_say(const Mat& harita, bool kucukIyi, int n, const std::vector<Point>& dogruSolUst, int yaricap, std::vector<Point>* yanlislar)
{
    Mat h = harita.clone();
    const float yasak = kucukIyi ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
    int isabet = 0;
    for (int k = 0; k < n; ++k) {
        double mn, mx; Point pmn, pmx;
        minMaxLoc(h, &mn, &mx, &pmn, &pmx);
        Point p = kucukIyi ? pmn : pmx;
        bool dogru = false;
        for (const Point& d : dogruSolUst)
            if (std::abs(p.x - d.x) <= 6 && std::abs(p.y - d.y) <= 6) { dogru = true; break; }
        if (dogru) ++isabet; else if (yanlislar) yanlislar->push_back(p);
        Rect bastir(p.x - yaricap, p.y - yaricap, 2 * yaricap + 1, 2 * yaricap + 1);
        h(bastir & Rect(0, 0, h.cols, h.rows)).setTo(yasak);
    }
    return isabet;
}

static void gorev3()
{
    baslik("GOREV 3: my_ssd ve my_ncc (kendi fonksiyonlarimiz) - OpenCV ile karsilastirma");
    std::cout << "NOT: elle yazilmis dongu yavastir; Release modunda birkac saniye surer, Debug'da cok daha uzun surer.\n";
    Mat A = gri_oku("fikstur_A.png"), B = gri_oku("fikstur_B.png"), sablon = gri_oku("sablon_parca.png");

    // ---- (a) fikstur_A uzerinde OpenCV ile karsilastirma ----
    std::cout << "\n(a) fikstur_A.png uzerinde:\n";
    auto t0 = std::chrono::steady_clock::now();
    Mat ssdA = my_ssd(A, sablon);
    double msSsd = ms_olc(t0);
    t0 = std::chrono::steady_clock::now();
    Mat nccA = my_ncc(A, sablon);
    double msNcc = ms_olc(t0);

    const int TEKRAR = 20;                                  // OpenCV çok hızlı; ortalama süre için tekrarla
    Mat cvSsd, cvNcc;
    matchTemplate(A, sablon, cvSsd, TM_SQDIFF);             // ısınma
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < TEKRAR; ++i) matchTemplate(A, sablon, cvSsd, TM_SQDIFF);
    double msCvSsd = ms_olc(t0) / TEKRAR;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < TEKRAR; ++i) matchTemplate(A, sablon, cvNcc, TM_CCOEFF_NORMED);
    double msCvNcc = ms_olc(t0) / TEKRAR;
    patchNaNs(cvNcc, 0.0);
    karsilastir("my_ssd  <->  cv::TM_SQDIFF", ssdA, cvSsd, msSsd, msCvSsd);
    karsilastir("my_ncc  <->  cv::TM_CCOEFF_NORMED", nccA, cvNcc, msNcc, msCvNcc);

    // ---- (b) fikstur_B (egimli isik) uzerinde ----
    std::cout << "\n(b) fikstur_B.png (egimli isik, vinyet, gurultu) uzerinde:\n";
    Mat ssdB = my_ssd(B, sablon), nccB = my_ncc(B, sablon);
    FiksturGT gt = fikstur_gt_oku("fikstur_B_dogru_cevap.json");
    std::vector<Point> dogruSolUst;
    for (const CepGT& c : gt.cepler)
        if (c.durum == "dolu" && !c.aciVar)
            dogruSolUst.emplace_back(cvRound(c.merkez.x) - sablon.cols / 2, cvRound(c.merkez.y) - sablon.rows / 2);
    const int N = static_cast<int>(dogruSolUst.size());

    double mn, mx; Point pmn, pmx;
    minMaxLoc(ssdB, &mn, nullptr, &pmn, nullptr);
    minMaxLoc(nccB, nullptr, &mx, nullptr, &pmx);
    Point2f cS(static_cast<float>(pmn.x + sablon.cols / 2), static_cast<float>(pmn.y + sablon.rows / 2));
    Point2f cN(static_cast<float>(pmx.x + sablon.cols / 2), static_cast<float>(pmx.y + sablon.rows / 2));
    std::cout << "  my_ssd en iyi (minimum) konum = (" << pmn.x << "," << pmn.y << ")  deger=" << f2(mn, 0) << "  -> " << cep_aciklama(en_yakin_cep(gt, cS, 12.f)) << "\n";
    std::cout << "  my_ncc en iyi (maksimum) konum = (" << pmx.x << "," << pmx.y << ")  skor=" << f2(mx, 4) << "  -> " << cep_aciklama(en_yakin_cep(gt, cN, 12.f)) << "\n";

    std::vector<Point> yanS, yanN;
    int isS = dogru_tepe_say(ssdB, true, N, dogruSolUst, sablon.cols / 2, &yanS);
    int isN = dogru_tepe_say(nccB, false, N, dogruSolUst, sablon.cols / 2, &yanN);
    std::cout << "  Dogru yonlu gercek parca sayisi (JSON) N = " << N << ". Her fonksiyonun en iyi N tepesinden kaci gercek bir parcaya denk geliyor?\n"
              << "     my_ssd : " << isS << " / " << N << "      my_ncc : " << isN << " / " << N << "\n";
    if (!yanS.empty()) {
        std::cout << "     my_ssd'nin 'dogru yonlu parca olmayan' tepeleri (sol-ust konum -> en yakin cep): ";
        for (const Point& p : yanS)
            std::cout << "(" << p.x << "," << p.y << ")->" << (en_yakin_cep(gt, Point2f(static_cast<float>(p.x + 34), static_cast<float>(p.y + 34)), 40.f) ?
                          cep_aciklama(en_yakin_cep(gt, Point2f(static_cast<float>(p.x + 34), static_cast<float>(p.y + 34)), 40.f)) : std::string("arka plan")) << "; ";
        std::cout << "\n";
    }

    // Gorsel: B uzerinde en iyi konumlar + iki skor haritasi
    Mat renkliB = renkli_oku("fikstur_B.png");
    Mat isaret = renkliB.clone();
    rectangle(isaret, Rect(pmn, sablon.size()), Scalar(0, 0, 255), 3);
    rectangle(isaret, Rect(pmx, sablon.size()), Scalar(0, 255, 0), 2);
    putText(isaret, "kirmizi: my_ssd en iyi   yesil: my_ncc en iyi", Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 255), 2);
    Mat mS, mN;
    normalize(ssdB, mS, 0, 255, NORM_MINMAX, CV_8U); mS = 255 - mS;
    normalize(nccB, mN, 0, 255, NORM_MINMAX, CV_8U);
    Mat cS3, cN3;
    applyColorMap(mS, cS3, COLORMAP_JET); applyColorMap(mN, cN3, COLORMAP_JET);
    Mat pS = Mat::zeros(B.size(), CV_8UC3), pN = Mat::zeros(B.size(), CV_8UC3);
    cS3.copyTo(pS(Rect(sablon.cols / 2, sablon.rows / 2, cS3.cols, cS3.rows)));
    cN3.copyTo(pN(Rect(sablon.cols / 2, sablon.rows / 2, cN3.cols, cN3.rows)));
    putText(pS, "my_ssd (ters; sicak=iyi)", Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 255, 255), 2);
    putText(pN, "my_ncc (sicak=iyi)", Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 255, 255), 2);
    Mat mozaik; hconcat(std::vector<Mat>{ isaret, pS, pN }, mozaik);
    imwrite(cikti("gorev3_fikstur_B_ssd_ncc.png"), mozaik);
    goster("Gorev 3 - fikstur_B: en iyi konumlar | my_ssd haritasi | my_ncc haritasi", mozaik, 1600, 600);
    std::cout << "\nKaydedildi: gorev3_fikstur_B_ssd_ncc.png\n";
    tus_bekle();
}

// ============================================================================
//  GÖREV 4 / 5 - Video sayımı
// ============================================================================
struct Iz { Point2f son; int kayip; bool sayildi; };

// Basit en-yakın-komşu izleyici; merkezi x = çizgi'yi soldan sağa geçen her izi BİR kez sayar
class CizgiSayaci {
public:
    explicit CizgiSayaci(float cizgi, float kapi = 40.f, int maksKayip = 6) : cizgi_(cizgi), kapi_(kapi), maksKayip_(maksKayip) {}
    void guncelle(const std::vector<Point2f>& merkezler, int kare)
    {
        std::vector<bool> kullanildi(izler_.size(), false);
        for (const Point2f& m : merkezler) {
            int en = -1; float enD = kapi_;
            for (size_t j = 0; j < izler_.size(); ++j) {
                if (kullanildi[j]) continue;
                float d = static_cast<float>(std::hypot(m.x - izler_[j].son.x, m.y - izler_[j].son.y));
                if (d < enD) { enD = d; en = static_cast<int>(j); }
            }
            if (en < 0) {
                izler_.push_back({ m, 0, m.x >= cizgi_ });          // çizginin sağında doğan iz sayılmaz
                kullanildi.push_back(true);
            } else {
                Iz& iz = izler_[static_cast<size_t>(en)];
                kullanildi[static_cast<size_t>(en)] = true;
                if (!iz.sayildi && iz.son.x < cizgi_ && m.x >= cizgi_) {     // soldan sağa geçiş
                    iz.sayildi = true;
                    gecisler_.push_back(kare);
                }
                iz.son = m; iz.kayip = 0;
            }
        }
        for (size_t j = 0; j < izler_.size(); ++j) if (!kullanildi[j]) ++izler_[j].kayip;
        izler_.erase(std::remove_if(izler_.begin(), izler_.end(), [this](const Iz& z) { return z.kayip > maksKayip_; }), izler_.end());
    }
    int sayi() const { return static_cast<int>(gecisler_.size()); }
    const std::vector<int>& gecisKareleri() const { return gecisler_; }
private:
    float cizgi_, kapi_;
    int maksKayip_;
    std::vector<Iz> izler_;
    std::vector<int> gecisler_;
};

static bool yazici_ac(VideoWriter& w, std::string& dosya, double fps, Size boyut)
{
    w.open(dosya, VideoWriter::fourcc('m', 'p', '4', 'v'), fps, boyut, true);
    if (w.isOpened()) return true;
    dosya = dosya.substr(0, dosya.find_last_of('.')) + ".avi";           // yedek: MJPG / avi
    w.open(dosya, VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, boyut, true);
    return w.isOpened();
}

struct VideoSonuc { int sayim = 0; std::vector<int> gecisler; int kare = 0; };

// Görev 4: Her karede parçaları bul, çizgiyi geçenleri say, sayaçlı çıktı videosunu kaydet
static VideoSonuc video_say(const std::string& videoAd, const Mat& sablon, float esik, const std::string& ciktiAd)
{
    VideoCapture cap(yol(videoAd));
    if (!cap.isOpened()) throw std::runtime_error("Video acilamadi: " + videoAd);
    double fps = cap.get(CAP_PROP_FPS);
    if (fps <= 0) fps = 30;
    Size boyut(static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH)), static_cast<int>(cap.get(CAP_PROP_FRAME_HEIGHT)));
    VideoWriter yazici;
    std::string cikisDosya = cikti(ciktiAd);
    bool yaziyor = yazici_ac(yazici, cikisDosya, fps, boyut);
    if (!yaziyor) std::cout << "UYARI: cikti videosu olusturulamadi (codec yok?)\n";

    CizgiSayaci sayac(static_cast<float>(SAYIM_CIZGISI_X));
    Mat kare, gri;
    int k = 0;
    while (cap.read(kare)) {
        cvtColor(kare, gri, COLOR_BGR2GRAY);
        std::vector<Tespit> d = parcalari_bul(gri, sablon, esik);
        std::vector<Point2f> merkezler;
        for (const Tespit& t : d) merkezler.push_back(kutu_merkezi(t.kutu));
        sayac.guncelle(merkezler, k);

        for (const Tespit& t : d) {
            rectangle(kare, t.kutu, Scalar(0, 255, 0), 2);
            putText(kare, f2(t.skor, 2), Point(t.kutu.x, t.kutu.y - 5), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 255, 255), 1);
        }
        line(kare, Point(SAYIM_CIZGISI_X, 0), Point(SAYIM_CIZGISI_X, kare.rows - 1), Scalar(0, 0, 255), 2);
        rectangle(kare, Rect(8, 8, 300, 70), Scalar(0, 0, 0), FILLED);
        putText(kare, "Sayac: " + std::to_string(sayac.sayi()), Point(16, 50), FONT_HERSHEY_SIMPLEX, 1.4, Scalar(0, 255, 255), 3);
        putText(kare, "Kare: " + std::to_string(k), Point(16, 72), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 1);
        if (yaziyor) yazici.write(kare);
        if (PENCERE_GOSTER && VIDEO_PENCERE) { imshow("Gorev 4 - " + videoAd, kare); waitKey(1); }
        ++k;
    }
    if (PENCERE_GOSTER && VIDEO_PENCERE) destroyAllWindows();
    VideoSonuc s;
    s.sayim = sayac.sayi(); s.gecisler = sayac.gecisKareleri(); s.kare = k;
    if (yaziyor) std::cout << "  cikti videosu kaydedildi: " << cikisDosya << "\n";
    return s;
}

static void video_raporla(const std::string& ad, const VideoSonuc& s, const VideoGT& gt)
{
    std::vector<int> hedefKareler;
    for (const auto& g : gt.gecisler) if (g.second == "hedef") hedefKareler.push_back(g.first);
    std::vector<bool> kullanildi(hedefKareler.size(), false);
    int eslesen = 0;
    std::vector<int> fazla;
    for (int f : s.gecisler) {
        int en = -1;
        for (size_t i = 0; i < hedefKareler.size(); ++i)
            if (!kullanildi[i] && std::abs(hedefKareler[i] - f) <= 2) { en = static_cast<int>(i); break; }
        if (en >= 0) { kullanildi[static_cast<size_t>(en)] = true; ++eslesen; } else fazla.push_back(f);
    }
    std::cout << "  " << ad << ": islenen kare = " << s.kare << " (JSON: " << gt.kareSayisi << ")\n"
              << "    BULUNAN sayim        : " << s.sayim << "\n"
              << "    DOGRU cevap (hedef)  : " << gt.hedef << "      (sayilmamasi gereken diger nesne: " << gt.diger << ")\n"
              << "    fark                 : " << (s.sayim - gt.hedef) << "   -> " << (s.sayim == gt.hedef ? "[OK] sayilar esit" : "[X] sayilar farkli") << "\n"
              << "    gecis karesi eslesmesi (+-2 kare): " << eslesen << " / " << gt.hedef << " dogru gecisle eslesti, "
              << fazla.size() << " fazla, " << (gt.hedef - eslesen) << " eksik\n";
    std::cout << "    bulunan gecis kareleri: ";
    for (int f : s.gecisler) std::cout << f << " ";
    std::cout << "\n    dogru   gecis kareleri: ";
    for (int f : hedefKareler) std::cout << f << " ";
    std::cout << "\n";
}

static void gorev4()
{
    baslik("GOREV 4: Videoda parca sayimi (x = 480 cizgisi, soldan saga)");
    Mat sablon = gri_oku("sablon_konveyor.png");
    std::cout << "Sablon: sablon_konveyor.png (" << sablon.cols << "x" << sablon.rows << "), esik = " << f2(VIDEO_ESIGI, 2) << ", NMS IoU = " << f2(NMS_ESIGI, 2) << "\n";
    const char* videolar[2][3] = { { "konveyor_kolay.mp4", "konveyor_kolay_dogru_cevap.json", "konveyor_kolay_cikti.mp4" },
                                   { "konveyor_zor.mp4",   "konveyor_zor_dogru_cevap.json",   "konveyor_zor_cikti.mp4" } };
    for (int i = 0; i < 2; ++i) {
        std::cout << "\n" << videolar[i][0] << " isleniyor...\n";
        VideoSonuc s = video_say(videolar[i][0], sablon, VIDEO_ESIGI, videolar[i][2]);
        video_raporla(videolar[i][0], s, video_gt_oku(videolar[i][1]));
    }
}

// ----- Görev 5: eşik taraması -----
struct EsikSatiri { float esik = 0; int sayim = 0, hedef = 0, kare = 0, somun = 0, diger = 0; };
struct Tarama {
    std::vector<EsikSatiri> satirlar;
    double enYuksekSkor = -1; int enIyiKare = -1; Rect enIyiKutu;
};

// Her karede skor haritası bir kez hesaplanır; her eşik için ayrı sayaç çalışır
static Tarama esik_taramasi(const std::string& videoAd, const Mat& sablon, const std::vector<float>& esikler, const VideoGT& gt, Mat* enIyiKareGoruntu)
{
    VideoCapture cap(yol(videoAd));
    if (!cap.isOpened()) throw std::runtime_error("Video acilamadi: " + videoAd);
    float enDusuk = *std::min_element(esikler.begin(), esikler.end());
    std::vector<CizgiSayaci> sayaclar(esikler.size(), CizgiSayaci(static_cast<float>(SAYIM_CIZGISI_X)));
    Tarama t;
    Mat kare, gri;
    int k = 0;
    while (cap.read(kare)) {
        cvtColor(kare, gri, COLOR_BGR2GRAY);
        Mat harita = skor_haritasi(gri, sablon);
        double mx; Point pm;
        minMaxLoc(harita, nullptr, &mx, nullptr, &pm);
        if (mx > t.enYuksekSkor) {
            t.enYuksekSkor = mx; t.enIyiKare = k; t.enIyiKutu = Rect(pm, sablon.size());
            if (enIyiKareGoruntu) *enIyiKareGoruntu = kare.clone();
        }
        std::vector<Aday> adaylar = yerel_tepeler(harita, enDusuk);
        for (size_t i = 0; i < esikler.size(); ++i) {
            std::vector<Tespit> d = nms_uygula(adaylar, sablon.size(), esikler[i]);
            std::vector<Point2f> m;
            for (const Tespit& x : d) m.push_back(kutu_merkezi(x.kutu));
            sayaclar[i].guncelle(m, k);
        }
        ++k;
    }
    for (size_t i = 0; i < esikler.size(); ++i) {
        EsikSatiri s;
        s.esik = esikler[i];
        s.sayim = sayaclar[i].sayi();
        std::vector<bool> kullanildi(gt.gecisler.size(), false);
        for (int f : sayaclar[i].gecisKareleri()) {
            int en = -1, enFark = 4;                       // ±3 kare içinde en yakın doğru geçiş
            for (size_t j = 0; j < gt.gecisler.size(); ++j) {
                int fark = std::abs(gt.gecisler[j].first - f);
                if (!kullanildi[j] && fark < enFark) { enFark = fark; en = static_cast<int>(j); }
            }
            if (en < 0) { ++s.diger; continue; }
            kullanildi[static_cast<size_t>(en)] = true;
            const std::string& tur = gt.gecisler[static_cast<size_t>(en)].second;
            if (tur == "hedef") ++s.hedef; else if (tur == "square") ++s.kare; else if (tur == "hex") ++s.somun; else ++s.diger;
        }
        t.satirlar.push_back(s);
    }
    return t;
}

static void tablo_yaz(const Tarama& t, const VideoGT& gt, std::ostream& os)
{
    os << " Esik | Sayim | Dogru hedef | Kacan hedef | Sayilan kare pul | Sayilan somun | Diger fazla\n"
       << "------+-------+-------------+-------------+------------------+---------------+------------\n";
    for (const EsikSatiri& s : t.satirlar)
        os << " " << std::setw(4) << f2(s.esik, 2) << " | " << std::setw(5) << s.sayim << " | " << std::setw(11) << s.hedef
           << " | " << std::setw(11) << (gt.hedef - s.hedef) << " | " << std::setw(16) << s.kare << " | " << std::setw(13) << s.somun
           << " | " << std::setw(10) << s.diger << "\n";
}

static void gorev5()
{
    baslik("GOREV 5: Esik ve sablon analizi (zor video)");
    Mat sablon = gri_oku("sablon_konveyor.png");
    VideoGT gt = video_gt_oku("konveyor_zor_dogru_cevap.json");
    int kareN = 0, somunN = 0, hedefN = 0;
    for (const auto& g : gt.gecisler) { if (g.second == "hedef") ++hedefN; else if (g.second == "square") ++kareN; else if (g.second == "hex") ++somunN; }
    std::cout << "Dogru cevap (zor video): hedef=" << hedefN << ", kare pul=" << kareN << ", altigen somun=" << somunN
              << "  (cizgiyi gecen toplam " << gt.gecisler.size() << " nesne; sadece hedefler sayilmali)\n";

    // 0,50 ... 0,95 arası 0,01 adımla tara; 0,05 adımlı satırlar asıl tablodur
    std::vector<float> ince;
    for (int p = 50; p <= 95; ++p) ince.push_back(static_cast<float>(p) / 100.f);
    std::cout << "Zor video sablon_konveyor.png ile taraniyor (tek gecis, " << ince.size() << " esik)...\n";
    Tarama t = esik_taramasi("konveyor_zor.mp4", sablon, ince, gt, nullptr);

    Tarama tablo;
    for (const EsikSatiri& s : t.satirlar) {
        int p = cvRound(s.esik * 100);
        if (p % 5 == 0 && p <= 90) tablo.satirlar.push_back(s);
    }
    std::cout << "\nTABLO (esik 0.5 -> 0.9, adim 0.05):\n";
    tablo_yaz(tablo, gt, std::cout);
    {
        std::ofstream csv(cikti("gorev5_esik_tablosu.csv"));
        csv << "esik,sayim,dogru_hedef,kacan_hedef,kare_pul,somun,diger\n";
        for (const EsikSatiri& s : t.satirlar)
            csv << f2(s.esik, 2) << "," << s.sayim << "," << s.hedef << "," << (gt.hedef - s.hedef) << "," << s.kare << "," << s.somun << "," << s.diger << "\n";
    }

    // Sınır eşikleri (0,01 adımlı tarama)
    float ilkKacan = -1, kareSon = -1, somunSon = -1;
    std::vector<float> kusursuz;
    for (const EsikSatiri& s : t.satirlar) {
        if (s.hedef < gt.hedef && ilkKacan < 0) ilkKacan = s.esik;
        if (s.kare > 0) kareSon = s.esik;
        if (s.somun > 0) somunSon = s.esik;
        if (s.hedef == gt.hedef && s.kare == 0 && s.somun == 0 && s.diger == 0) kusursuz.push_back(s.esik);
    }
    std::cout << "\nSINIR ESIKLERI (0.01 adimli ince taramadan):\n";
    if (ilkKacan > 0) std::cout << "  * Hedef parcalar esik >= " << f2(ilkKacan, 2) << " olunca KACMAYA baslar (ilk eksik sayim).\n";
    else std::cout << "  * Taranan aralikta hedef kacmadi.\n";
    if (kareSon > 0) std::cout << "  * Kare pul esik <= " << f2(kareSon, 2) << " iken yanlislikla SAYILMAYA baslar.\n";
    else std::cout << "  * Kare pul taranan aralikta hic sayilmadi.\n";
    if (somunSon > 0) std::cout << "  * Altigen somun esik <= " << f2(somunSon, 2) << " iken yanlislikla SAYILMAYA baslar.\n";
    else std::cout << "  * Somun taranan aralikta hic sayilmadi.\n";
    if (!kusursuz.empty())
        std::cout << "  * Tam dogru sayim (" << gt.hedef << " hedef, 0 yanlis, 0 kacan) araligi: " << f2(kusursuz.front(), 2) << " - " << f2(kusursuz.back(), 2) << "\n";
    else std::cout << "  * Hicbir esikte tam dogru sayim elde edilemedi.\n";

    // ---- Fikstür şablonunu videoda dene ----
    std::cout << "\n--------------------------------------------------------------\n"
              << "FIKSTUR SABLONU (sablon_parca.png) VIDEODA\n"
              << "--------------------------------------------------------------\n";
    Mat fsablon = gri_oku("sablon_parca.png");
    std::vector<float> bes;
    for (int p = 50; p <= 90; p += 5) bes.push_back(static_cast<float>(p) / 100.f);
    const char* vids[2][2] = { { "konveyor_zor.mp4", "konveyor_zor_dogru_cevap.json" }, { "konveyor_kolay.mp4", "konveyor_kolay_dogru_cevap.json" } };
    Mat enIyi;
    for (int i = 0; i < 2; ++i) {
        VideoGT g = video_gt_oku(vids[i][1]);
        Mat kareGor;
        Tarama ft = esik_taramasi(vids[i][0], fsablon, bes, g, &kareGor);
        std::cout << "\n" << vids[i][0] << " - fikstur sablonuyla: tum karelerdeki en yuksek TM_CCOEFF_NORMED skoru = " << f2(ft.enYuksekSkor, 3)
                  << " (kare " << ft.enIyiKare << ")  [dogru hedef sayisi " << g.hedef << "]\n";
        tablo_yaz(ft, g, std::cout);
        if (i == 0) {
            enIyi = kareGor;
            rectangle(enIyi, ft.enIyiKutu, Scalar(0, 0, 255), 2);
            putText(enIyi, "fikstur sablonuyla en iyi eslesme: " + f2(ft.enYuksekSkor, 3), Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 255), 2);
        }
    }
    std::cout << "\nYORUM: Fikstur sablonu gri/metal bir fikstur zemininde, parcanin etrafinda koyu bir cep halkasi ve fikstur isigi ile\n"
              << "cekilmistir; konveyor videosunda ise parca koyu bantta, halkasiz ve farkli aydinlatmayla gorunur. Sablondaki arka plan/halka\n"
              << "pikselleri sahnede yoktur, bu yuzden skorlar dusuk kalir ve esige gore sayim kacar. Sablon aranan sahneden (ayni kamera,\n"
              << "isik, olcek ve arka plan) yalnizca parcayi kapsayacak sekilde kirpilmalidir.\n";

    // Şablon karşılaştırma görseli
    {
        Mat s1 = renkli_oku("sablon_parca.png"), s2 = renkli_oku("sablon_konveyor.png");
        Mat tuval(260, enIyi.empty() ? 400 : enIyi.cols, CV_8UC3, Scalar(40, 40, 40));
        Mat b1, b2;
        resize(s1, b1, Size(), 2.5, 2.5, INTER_NEAREST); resize(s2, b2, Size(), 2.5, 2.5, INTER_NEAREST);
        b1.copyTo(tuval(Rect(20, 50, b1.cols, b1.rows)));
        b2.copyTo(tuval(Rect(260, 50, b2.cols, b2.rows)));
        putText(tuval, "sablon_parca.png (fikstur)", Point(20, 30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 255, 255), 1);
        putText(tuval, "sablon_konveyor.png (video)", Point(260, 30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 255, 255), 1);
        Mat sonuc = tuval;
        if (!enIyi.empty()) vconcat(tuval, enIyi, sonuc);
        imwrite(cikti("gorev5_sablon_karsilastirma.png"), sonuc);
        goster("Gorev 5 - fikstur sablonu ile konveyor sablonu", sonuc, 1000, 800);
    }
    std::cout << "\nKaydedildi: gorev5_esik_tablosu.csv, gorev5_sablon_karsilastirma.png\n";
    tus_bekle();
}

// ============================================================================
int main()
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        // veri klasörünü bul ve çıktıları orada üret
        std::string p = yol("fikstur_A.png");
        g_klasor = p.substr(0, p.size() - std::string("fikstur_A.png").size());
        std::cout << "Veri klasoru: " << (g_klasor.empty() ? "(calisma klasoru)" : g_klasor) << "\n";

        gorev1();
        gorev2();
        gorev3();
        gorev4();
        gorev5();
        std::cout << "\nTum gorevler tamamlandi.\n";
    }
    catch (const cv::Exception& e) {
        std::cerr << "OpenCV hatasi: " << e.what() << std::endl;
        return 1;
    }
    catch (const std::exception& e) {
        std::cerr << "Hata: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
