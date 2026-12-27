"""Check the rendered bilingual portfolio navigation and selected content."""

from pathlib import Path
from urllib.parse import urlparse

from check_navigation_accessibility import Document


MAIN_ROUTES = ("", "work/", "publications/", "posts/", "cv/")
FEATURED_ARTICLES = (
    "/posts/llm-agents/",
    "/posts/evaluating-llms/",
    "/posts/model-extraction-attacks/",
    "/posts/speaker-anonymization/",
)


def links(node):
    return [child for child in node.descendants() if child.tag == "a"]


def hrefs(node):
    return [link.attrs["href"] for link in links(node)]


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "public"
    for prefix, language, experience in (("", "en", "experience"), ("/de", "de", "berufserfahrung")):
        local = root / prefix.strip("/")
        for route in MAIN_ROUTES:
            page = Document(local / route / "index.html")
            menu = next(node for node in page.root.descendants() if node.attrs.get("id") == "menu")
            assert [urlparse(url).path for url in hrefs(menu)] == [
                f"{prefix}/{entry}" for entry in MAIN_ROUTES[1:]
            ], (language, route)
            assert page.elements("primary-navigation")[0].tag == "nav"
            assert len(page.elements("header-controls")) == 1
            assert len([node for node in page.elements("header-controls")[0].descendants() if node.attrs.get("id") == "theme-toggle"]) == 1
            current = [link for link in links(menu) if link.attrs.get("aria-current") == "page"]
            assert len(current) == (1 if route else 0)
            if route:
                assert urlparse(current[0].attrs["href"]).path == f"{prefix}/{route}"
            assert "data-cv-link" in links(menu)[-1].attrs
            assert urlparse(hrefs(page.elements("logo")[0])[0]).path == f"{prefix}/"
            assert hrefs(page.elements("language-selector")[0]) == [f"/{route}", f"/de/{route}"]
            icons = [urlparse(node.attrs["href"]).path for node in page.root.descendants()
                     if node.tag == "link" and node.attrs.get("rel") in ("icon", "apple-touch-icon", "mask-icon")]
            assert icons == ["/brand/orbit-v1.ico", "/brand/orbit-v1-16.png",
                             "/brand/orbit-v1-32.png", "/brand/orbit-v1-touch.png", "/brand/orbit-v1-mask.svg"], icons
            assert all((root / icon.lstrip("/")).exists() for icon in icons)


            footer = page.elements("footer")[0]
            actions = page.elements("footer-actions")[0]
            assert actions.tag == "nav" and actions.attrs.get("aria-label")
            assert "Akshat Gupta" in footer.text()
            assert hrefs(actions) == [
                "mailto:akshat41121995@gmail.com", "https://github.com/Akshat4112",
                "https://www.linkedin.com/in/akshat-rg/", f"{prefix}/privacy/",
            ]
            assert page.elements("analytics-footer-link")[0].text() == (
                "Datenschutz" if prefix else "Privacy"
            )

        home = Document(local / "index.html")
        assert not home.elements("intro-portrait")
        assert home.elements("intro-location")[0].text() == (
            "Angewandte KI" if prefix else "Applied AI"
        )
        assert "https://additiv.com/" in hrefs(home.elements("intro-opening")[0])
        assert hrefs(home.elements("intro-actions")[0]) == [
            f"{prefix}/work/", f"{prefix}/cv/", "https://github.com/Akshat4112",
            "https://www.linkedin.com/in/akshat-rg/",
        ]
        assert home.elements("intro-role")[0].text() == "AI Engineer"
        assert not home.elements("intro-bio") and not home.elements("intro-selected")
        assert len(home.elements("topic-button")) == 3
        assert all(node.attrs.get("aria-pressed") == "false" for node in home.elements("topic-button"))
        assert [node.attrs.get("data-select") for node in home.elements("topic-button")] == ["evidence", "agents", "evaluation"]
        assert [hrefs(card)[0] for card in home.elements("index-item")] == [
            "/posts/rag-and-llms/", "/posts/llm-agents/", "/posts/pdf-tools-output-validation/",
        ]
        assert all(links(card)[0].attrs.get("hreflang") == "en" for card in home.elements("index-item"))
        assert ("EN" in home.elements("index-item")[0].text()) == bool(prefix)
        assert len([node for node in home.root.descendants() if node.attrs.get("id") == "theme-toggle"]) == 1
        assert len([node for node in home.root.descendants() if node.tag == "script" and node.attrs.get("src") == "/js/research-map.js"]) == 1

        cv = Document(local / "cv/index.html")
        cv_link = home.elements("cv-link")[0]
        assert cv_link.attrs.get("href") == f"{prefix}/cv/"
        assert "data-cv-link" in cv_link.attrs
        assert not any(node.attrs.get("id") == experience for node in cv.root.descendants())
        assert "additiv" not in cv.elements("post-content")[0].text()
        assert "PDF" in cv.elements("post-content")[0].text()
        assert any(node.tag == "meta" and node.attrs.get("name") == "robots" and "noindex" in node.attrs.get("content", "") for node in cv.root.descendants())

        work = Document(local / "work/index.html").elements("post-content")[0]
        assert [node.attrs.get("id") for node in work.descendants() if node.tag == "h2"] == [
            "enterprise-ki-plattformen" if prefix else "enterprise-ai-platform-engineering",
            "selected-public-projects", "independent-experiments", "more-open-source-work",
        ]
        assert [node.attrs.get("id") for node in work.descendants() if node.tag == "h3" and node.attrs.get("id")] == [
            "finplainlm", "glyphnet", "pdf-tools-mypdfplace", "immopilot-de", "nettopilot-de",
        ]
        assert len([node for node in work.descendants() if node.has_class("enterprise-card")]) == 3
        assert len([node for node in work.descendants() if node.has_class("work-card")]) == 5
        assert len([node for node in work.descendants() if node.has_class("work-card-featured")]) == 2
        workpage = Document(local / "work/index.html")
        assert hrefs(workpage.elements("work-jump")[0]) == [
            "#enterprise-ki-plattformen" if prefix else "#enterprise-ai-platform-engineering",
            "#selected-public-projects", "#pdf-tools-mypdfplace", "#independent-experiments",
        ]
        assert workpage.elements("work-architecture")[0].tag == "details"
        assert len(list(workpage.elements("work-focus")[0].descendants())) >= 4
        assert len(workpage.elements("work-card-wide")) == 1
        assert "CC BY-NC-SA 3.0" in work.text()
        assert "https://github.com/Akshat4112/Glyphnet" in hrefs(work)
        assert any(node.tag == "img" and node.attrs.get("src") == "/publications/architecture.png" for node in work.descendants())
        public_app = "https://mypdfplace.de/de/" if prefix else "https://mypdfplace.de/"
        assert public_app in hrefs(work)
        assert "https://akshat4112.github.io/pdf-tools/" not in hrefs(work)
        assert "/posts/evaluating-llms/" in hrefs(work)
        assert "https://github.com/Akshat4112/unsupervised-speaker-diarization" not in hrefs(work)
        assert any(node.tag == "img" and node.attrs.get("src") == "/projects/pdf-tools-home.jpg"
                   for node in work.descendants())

        research = Document(local / "publications/index.html").elements("post-content")[0]
        assert [node.attrs.get("id") for node in research.descendants() if node.tag == "h2"][:3] == [
            "glyphnet", "kggldm", "speakerdiff",
        ]
        assert len([node for node in research.descendants() if node.tag == "h2"]) == 5
        for image in ("/publications/architecture.png", "/projects/research/kggldm-concept.svg",
                      "/projects/research/speakerdiff-concept.svg"):
            assert any(node.tag == "img" and node.attrs.get("src") == image and node.attrs.get("alt")
                       for node in research.descendants()), (language, image)
            assert (root / image.lstrip("/")).exists(), image
        assert {"https://github.com/Akshat4112/syntactic-error-in-neural-networks",
                "https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition"} <= set(hrefs(research))
        assert any(node.tag == "img" and node.attrs.get("src") == "/projects/pdf-tools-local-processing.svg"
                   for node in work.descendants())
        assert {"/publications/glyphnet/", "https://arxiv.org/abs/2306.10392",
                "https://huggingface.co/datasets/Akshat4112/Glyphnet",
                "https://www.ki.uni-stuttgart.de/departments/ac/teaching/student-theses/KGGLDM--Knowledge-Graph-Guided-Diffusion-Models-for-advanced-learning/",
                "https://github.com/Akshat4112/speaker-diffusion"} <= set(hrefs(research))

        writing = Document(local / "posts/index.html")
        featured = writing.elements("featured-writing")[0]
        assert hrefs(featured) == list(FEATURED_ARTICLES)
        if prefix:
            assert len([node for node in featured.descendants() if node.has_class("language-badge")]) == 4
            assert all(link.attrs.get("hreflang") == "en" for link in links(featured))
        assert not Document(root / "posts/page/2/index.html").elements("featured-writing")

    for path in root.rglob("*.html"):
        assert not any("1Qj6kaZXM40ixUgOAewhZlTj57piWERSw" in url
                       for url in hrefs(Document(path).root)), f"Retired CV link: {path}"
    print("Bilingual navigation, footer, web CV, and featured portfolio content verified.")


if __name__ == "__main__":
    main()
