"""Optional local UI check (requires playwright and Chromium)."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"),headless=True,args=["--no-sandbox"])
    for w,h,label in [(1440,1000,"desktop"),(390,844,"mobile")]:
        page=b.new_page(viewport={"width":w,"height":h})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.goto((root/"demo/index.html").as_uri())
        assert page.locator(".metric").count()==4
        assert page.locator("#groupTable tbody tr").count()==4
        page.get_by_role("button",name="Balanced accuracy",exact=True).click()
        assert page.get_by_role("button",name="Balanced accuracy",exact=True).get_attribute("aria-pressed")=="true"
        page.get_by_role("button",name="Forest without sex",exact=True).first.click()
        assert page.locator("#importance .bar-top").count()==4
        assert "Forest without sex" in page.locator("#groupTable caption").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        page.get_by_role("button",name="Forest",exact=True).first.click()
        page.get_by_role("button",name="ROC AUC",exact=True).click()
        page.screenshot(path=str(root/f"results/dashboard-{label}.png"),full_page=True)
        page.close()
        print(label,"OK")
    b.close()
