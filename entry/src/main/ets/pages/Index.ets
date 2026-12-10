import { EncounterRecord, ThermalPolicyState } from '../models/CarPalTypes';

/**
 * CarPal 车伴主界面骨架。
 * 采用深色车载 HUD 风格与响应式分割布局：
 * - 竖屏上下分栏，横屏左右分栏；
 * - 预览区后续挂载 CameraKit + XComponent；
 * - 记录区展示实时识别状态与同行车辆列表。
 */
@Entry
@Component
struct Index {
  @State private isLandscape: boolean = false;
  @State private thermalState: ThermalPolicyState = ThermalPolicyState.NORMAL;
  @State private currentRoad: string = '等待定位接入...';
  @State private encounters: EncounterRecord[] = [];

  build() {
    Flex({
      direction: this.isLandscape ? FlexDirection.Row : FlexDirection.Column
    }) {
      // 上/左侧：相机预览与检测框叠加区（M1 阶段接入 XComponent）
      Stack({ alignContent: Alignment.TopStart }) {
        Column() {
          Text('后置相机预览区（待接入 CameraKit）')
            .fontSize(16)
            .fontColor($r('app.color.hud_text_primary'))
          Text('NPU 目标检测 + CoreVisionKit 车牌识别')
            .fontSize(12)
            .fontColor($r('app.color.hud_text_secondary'))
            .margin({ top: 6 })
        }
        .width('100%')
        .height('100%')
        .justifyContent(FlexAlign.Center)
        .backgroundColor($r('app.color.hud_surface'))

        Row() {
          Text(`温控状态: ${this.thermalState}`)
            .fontSize(12)
            .fontColor($r('app.color.hud_text_primary'))
            .padding({ left: 10, right: 10, top: 4, bottom: 4 })
            .backgroundColor('#99000000')
            .borderRadius(6)
        }
        .padding(12)
      }
      .width(this.isLandscape ? '50%' : '100%')
      .height(this.isLandscape ? '100%' : '45%')

      // 下/右侧：当前道路摘要与同行车辆列表
      Column() {
        Row() {
          Text('同行车辆记录')
            .fontSize(16)
            .fontWeight(FontWeight.Medium)
            .fontColor($r('app.color.hud_text_primary'))
          Blank()
          Text(this.currentRoad)
            .fontSize(12)
            .fontColor($r('app.color.hud_text_secondary'))
        }
        .width('100%')
        .padding({ left: 16, right: 16, top: 12, bottom: 10 })

        if (this.encounters.length === 0) {
          Column() {
            Text('暂无同行车辆记录')
              .fontSize(14)
              .fontColor($r('app.color.hud_text_secondary'))
            Text('行驶中识别到同向车辆后将在此处实时显示')
              .fontSize(12)
              .fontColor($r('app.color.hud_text_secondary'))
              .margin({ top: 6 })
          }
          .width('100%')
          .layoutWeight(1)
          .justifyContent(FlexAlign.Center)
        } else {
          List({ space: 8 }) {
            ForEach(this.encounters, (item: EncounterRecord) => {
              ListItem() {
                Row() {
                  Column() {
                    Text(item.plateNo)
                      .fontSize(15)
                      .fontWeight(FontWeight.Bold)
                      .fontColor($r('app.color.hud_text_primary'))
                    Text(`${item.roadName} · ${item.brandModel}`)
                      .fontSize(12)
                      .fontColor($r('app.color.hud_text_secondary'))
                      .margin({ top: 2 })
                  }
                  .alignItems(HorizontalAlign.Start)

                  Blank()

                  Text(`${item.durationSec}s`)
                    .fontSize(14)
                    .fontColor($r('app.color.hud_accent'))
                }
                .width('100%')
                .padding(12)
                .backgroundColor($r('app.color.hud_surface'))
                .borderRadius(8)
              }
            }, (item: EncounterRecord) => `${item.tripId}_${item.plateNo}_${item.firstSeenAt}`)
          }
          .width('100%')
          .layoutWeight(1)
          .padding({ left: 12, right: 12, bottom: 12 })
        }
      }
      .width(this.isLandscape ? '50%' : '100%')
      .height(this.isLandscape ? '100%' : '55%')
      .backgroundColor($r('app.color.hud_background'))
    }
    .width('100%')
    .height('100%')
    .onAreaChange((_oldVal: Area, newVal: Area) => {
      const width = Number(newVal.width);
      const height = Number(newVal.height);
      this.isLandscape = width > height;
    })
  }
}
